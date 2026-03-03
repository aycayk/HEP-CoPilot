"""
Terminologist Agent - HEP domain expert for term extraction and explanation
Enhanced version with:
- Context-aware DB caching via context_hash (term + context scope)
- Backward-compatible DB fallback if schema not migrated
- Robust JSON parsing via json.JSONDecoder().raw_decode scanning
- Explicit citation mapping: [1]=Source 1, [2]=Source 2, [3]=Source 3
"""

import json
import re
import time
import hashlib
import os
from typing import List, Dict, Any, Optional, Tuple

from config.ollama_client import get_ollama_client
from utils.logger import logger


class TerminologistAgent:
    """
    Expert agent for particle physics terminology

    Responsibilities:
    - Extract HEP-specific terms from LaTeX/text
    - Provide expert explanations with pronunciation, natural form
    - Cache results to PostgreSQL for reuse (context-aware)
    - Answer user questions about physics terminology (RAG-style)
    """

    # ----------------------------
    # INIT
    # ----------------------------
    def __init__(self, ollama_client=None, cache_db: bool = True, cache_path: Optional[str] = None):
        self.ollama = ollama_client or get_ollama_client()
        self.cache_db = cache_db
        if self.cache_db:
            from database.db_manager import DatabaseManager
            self.db = DatabaseManager()
        else:
            self.db = None
        self.cache: Dict[str, Dict[str, Any]] = {}  # in-memory cache
        self.cache_path = cache_path
        self._paper_section_map = {}

        if self.cache_path:
            self._load_checkpoint()

        logger.info("✅ Terminologist Agent initialized (enhanced)")

    # ----------------------------
    # HELPERS: HASHING & NORMALIZATION
    # ----------------------------
    def _normalize_context(self, context: str, max_len: int = 800) -> str:
        """
        Normalize context for stable hashing:
        - collapse whitespace
        - strip
        - truncate to max_len
        """
        if not context:
            return ""
        ctx = re.sub(r"\s+", " ", context).strip()
        return ctx[:max_len]

    def _compute_context_hash(
        self,
        term: str,
        context: str,
        paper_id: Optional[int] = None,
        section_id: Optional[int] = None
    ) -> str:
        """
        Compute stable hash for caching term explanations scoped to context.
        Includes optional paper_id/section_id to avoid cross-paper collisions.
        """
        ctx = self._normalize_context(context)
        scope = f"term={term}|ctx={ctx}"
        if paper_id is not None:
            scope += f"|paper_id={paper_id}"
        if section_id is not None:
            scope += f"|section_id={section_id}"
        return hashlib.sha256(scope.encode("utf-8")).hexdigest()

    # ----------------------------
    # TERM EXPLANATION
    # ----------------------------
    def explain_term(
        self,
        term: str,
        context: str,
        use_cache: bool = True,
        paper_id: Optional[int] = None,
        section_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Explain a single HEP term using LLM.

        Cache strategy:
        - In-memory: key uses context_hash
        - DB: prefers (term, context_hash) if available; else falls back to old (term) cache

        Returns JSON dict:
        {
            'term': str,
            'pronunciation': str,
            'natural_form': str,
            'explanation': str,
            'usecase': str
        }
        """
        context_hash = self._compute_context_hash(term, context, paper_id, section_id)
        cache_key = f"{term}|{context_hash}"

        # in-memory cache
        if use_cache and cache_key in self.cache:
            logger.info(f"Cache hit (memory): {term}")
            return self.cache[cache_key]

        # DB cache
        if use_cache and self.cache_db:
            cached = self._get_from_db(term=term, context_hash=context_hash)
            if cached:
                logger.info(f"Cache hit (database): {term}")
                self.cache[cache_key] = cached
                return cached

        # LLM call
        prompt = self._get_explanation_prompt(term, context)

        try:
            response = self.ollama.generate(
                model="llama3.2",
                prompt=prompt,
                options={"temperature": 0.1},
            )

            if isinstance(response, dict):
                response_text = response.get("response", str(response))
            elif hasattr(response, "response"):
                response_text = response.response
            else:
                response_text = str(response)

            result = self._parse_json_response_robust(response_text)
            if result:
                # enforce required fields + stability
                result = self._coerce_term_result(term, result)

                self.cache[cache_key] = result

                if self.cache_db:
                    self._save_to_db(result, context_hash=context_hash)

                logger.info(f"Explained: {term} → {result.get('natural_form', 'N/A')}")
                return result

            logger.warning(f"Failed to parse LLM response for: {term}")
            return self._fallback_result(term)

        except Exception as e:
            logger.error(f"Error explaining term '{term}': {e}")
            return self._fallback_result(term)

    def _coerce_term_result(self, term: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure output dict contains required keys, and that term matches input.
        """
        out = {
            "term": term,
            "pronunciation": str(result.get("pronunciation", "") or "").strip(),
            "natural_form": str(result.get("natural_form", "") or "").strip(),
            "explanation": str(result.get("explanation", "") or "").strip(),
            "usecase": str(result.get("usecase", "") or "").strip(),
        }
        if not out["natural_form"]:
            out["natural_form"] = term.replace("\\", "").replace("$", "")
        if not out["explanation"]:
            out["explanation"] = "Technical term in particle physics"
        return out

    def _get_explanation_prompt(self, term: str, context: str) -> str:
        return f"""You are an expert in High Energy Physics (HEP) and particle physics terminology.

Explain the following technical term in the context provided.

TERM: {term}

CONTEXT: {context}

REQUIREMENTS:
1) Provide pronunciation (how it's spoken aloud, e.g., "p-T" for \\pt)
2) Natural form (full descriptive name without LaTeX, e.g., "transverse momentum")
3) Technical explanation in plain English (NO LaTeX symbols, include units, e.g., "momentum perpendicular to beam axis, measured in GeV")
4) Use case in the given context (how it's specifically used here)

OUTPUT FORMAT (JSON only, no markdown):
{{
  "term": "{term}",
  "pronunciation": "how to pronounce",
  "natural_form": "full descriptive name",
  "explanation": "technical explanation with units",
  "usecase": "how it's used in this context"
}}

Return ONLY the JSON object.
"""

    # ----------------------------
    # ROBUST JSON PARSING (FIXED)
    # ----------------------------
    def _parse_json_response_robust(self, response: str) -> Optional[Dict[str, Any]]:
        """
        Robust JSON parsing:
        - strips markdown code fences
        - scans for first valid JSON object using JSONDecoder.raw_decode
        - fixes invalid backslash escape sequences conservatively if needed
        """
        try:
            text = (response or "").strip()

            # Remove markdown code blocks
            if "```" in text:
                # try to extract the largest fenced block first
                parts = text.split("```")
                # typical patterns: ```json ... ``` or ``` ... ```
                if len(parts) >= 3:
                    text = parts[1]
                    # if it begins with 'json\n', strip that
                    text = re.sub(r"^\s*json\s*\n", "", text, flags=re.IGNORECASE).strip()

            # First attempt: scan for JSON object using raw_decode
            decoder = json.JSONDecoder()
            for start_idx in self._candidate_json_starts(text):
                try:
                    obj, end_idx = decoder.raw_decode(text[start_idx:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue

            # Second attempt: apply conservative invalid escape fix, then scan again
            fixed = re.sub(r'(?<!\\)\\(?![\\"bfnrtu/])', r"\\\\", text)
            for start_idx in self._candidate_json_starts(fixed):
                try:
                    obj, end_idx = decoder.raw_decode(fixed[start_idx:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue

            return None

        except Exception as e:
            logger.error(f"JSON parse error (robust): {e}")
            return None

    def _candidate_json_starts(self, text: str) -> List[int]:
        """
        Return indices where a JSON object might start.
        """
        return [m.start() for m in re.finditer(r"\{", text or "")]

    def _fallback_result(self, term: str) -> Dict[str, Any]:
        return {
            "term": term,
            "pronunciation": "",
            "natural_form": term.replace("\\", "").replace("$", ""),
            "explanation": "Technical term in particle physics",
            "usecase": "",
        }

    # ----------------------------
    # DATABASE CACHING (CONTEXT-AWARE + BACKWARD COMPATIBLE)
    # ----------------------------
    def _db_has_context_hash_schema(self) -> bool:
        """
        Detect if extracted_terms table has context_hash column.
        Works best on PostgreSQL information_schema.
        """
        try:
            with self.db.get_cursor() as cur:
                cur.execute(
                    """
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'extracted_terms'
                      AND column_name = 'context_hash'
                    LIMIT 1
                    """
                )
                return cur.fetchone() is not None
        except Exception:
            # If this fails (permissions / DB type), assume not migrated.
            return False

    def _get_from_db(self, term: str, context_hash: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Retrieve cached term from database.
        Prefer (term, context_hash) if schema supports it; else fallback to term-only.
        """
        try:
            with self.db.get_cursor() as cur:
                if context_hash and self._db_has_context_hash_schema():
                    cur.execute(
                        """
                        SELECT term, pronunciation, natural_form, explanation, usecase
                        FROM extracted_terms
                        WHERE term = %s AND context_hash = %s
                        ORDER BY updated_at DESC NULLS LAST
                        LIMIT 1
                        """,
                        (term, context_hash),
                    )
                else:
                    # backward compatible: old schema
                    cur.execute(
                        """
                        SELECT term, pronunciation, natural_form, explanation, usecase
                        FROM extracted_terms
                        WHERE term = %s
                        ORDER BY updated_at DESC NULLS LAST
                        LIMIT 1
                        """,
                        (term,),
                    )

                result = cur.fetchone()
                if result:
                    return {
                        "term": result["term"],
                        "pronunciation": result["pronunciation"],
                        "natural_form": result["natural_form"],
                        "explanation": result["explanation"],
                        "usecase": result["usecase"],
                    }
                return None

        except Exception as e:
            logger.error(f"Database cache read error: {e}")
            return None

    def _save_to_db(self, term_data: Dict[str, Any], context_hash: Optional[str] = None):
        """
        Save term explanation to database.
        If schema migrated, write context_hash and conflict on (term, context_hash).
        Else fallback to legacy conflict on (term).
        """
        try:
            with self.db.get_cursor() as cur:
                if context_hash and self._db_has_context_hash_schema():
                    payload = dict(term_data)
                    payload["context_hash"] = context_hash

                    cur.execute(
                        """
                        INSERT INTO extracted_terms (
                            term, context_hash, pronunciation, natural_form, explanation, usecase
                        ) VALUES (
                            %(term)s, %(context_hash)s, %(pronunciation)s, %(natural_form)s, %(explanation)s, %(usecase)s
                        )
                        ON CONFLICT (term, context_hash) DO UPDATE SET
                            pronunciation = EXCLUDED.pronunciation,
                            natural_form = EXCLUDED.natural_form,
                            explanation = EXCLUDED.explanation,
                            usecase = EXCLUDED.usecase,
                            frequency = extracted_terms.frequency + 1,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        payload,
                    )
                else:
                    # legacy write
                    cur.execute(
                        """
                        INSERT INTO extracted_terms (
                            term, pronunciation, natural_form, explanation, usecase
                        ) VALUES (
                            %(term)s, %(pronunciation)s, %(natural_form)s, %(explanation)s, %(usecase)s
                        )
                        ON CONFLICT (term) DO UPDATE SET
                            pronunciation = EXCLUDED.pronunciation,
                            natural_form = EXCLUDED.natural_form,
                            explanation = EXCLUDED.explanation,
                            usecase = EXCLUDED.usecase,
                            frequency = extracted_terms.frequency + 1,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        term_data,
                    )

        except Exception as e:
            logger.error(f"Database cache write error: {e}")

    # ----------------------------
    # BATCH PROCESSING + CHECKPOINT
    # ----------------------------
    def enrich_terms_batch(self, terms: List[Dict[str, str]], delay: float = 0.5) -> List[Dict[str, Any]]:
        enriched = []
        total = len(terms)

        for i, term_info in enumerate(terms, 1):
            term = term_info["term"]
            logger.info(f"Processing term {i}/{total}: {term}")

            result = self.explain_term(
                term=term_info["term"],
                context=term_info.get("context", ""),
                paper_id=term_info.get("paper_id"),
                section_id=term_info.get("section_id"),
            )

            record = {
                "id": term_info.get("id", f"TERM_{i}"),
                "term": term,
                "context": term_info.get("context", ""),
                "pronunciation": result.get("pronunciation", ""),
                "natural_form": result.get("natural_form", ""),
                "explanation": result.get("explanation", ""),
                "usecase": result.get("usecase", ""),
            }

            enriched.append(record)

            if self.cache_path:
                self._save_checkpoint(enriched)
                logger.debug(f"💾 Checkpoint saved: {i}/{total} terms")

            logger.info(f"✅ Enriched: {term} ➡️ {record['natural_form']}")

            if i < total:
                time.sleep(delay)

        logger.info(f"🎉 Batch complete: {len(enriched)}/{total} terms enriched")
        return enriched

    def _save_checkpoint(self, enriched_terms: List[Dict[str, Any]]):
        try:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(enriched_terms, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Checkpoint save failed: {e}")

    def _load_checkpoint(self):
        try:
            import os

            if os.path.exists(self.cache_path):
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                logger.info(f"📂 Loaded checkpoint: {len(data)} terms from {self.cache_path}")
                return data
        except Exception as e:
            logger.warning(f"Checkpoint load failed: {e}")
        return []

    # ----------------------------
    # TERM EXTRACTION (Pipeline Integration)
    # ----------------------------
    def extract_unique_terms(self, sections: List[Dict]) -> List[Dict]:
        terms_dict = {}

        for section in sections:
            if not isinstance(section, dict):
                logger.warning(f"Section is not a dict, got {type(section)}")
                continue

            context = section.get("pure_text") or section.get("content", "")

            for group in ["indexed_extracted_math_terms", "indexed_extracted_backslash_terms"]:
                for term in section.get(group, []):
                    key = term.get("term", "")
                    if key and key not in terms_dict:
                        terms_dict[key] = {
                            "id": term.get("id", f"TERM_{len(terms_dict)}"),
                            "term": key,
                            "context": context[:500],
                            # optional scope fields if upstream provides them
                            "paper_id": section.get("paper_id"),
                            "section_id": section.get("section_id"),
                        }

        unique_terms = list(terms_dict.values())
        logger.info(f"📋 Extracted {len(unique_terms)} unique terms from {len(sections)} sections")
        return unique_terms

    # ----------------------------
    # TEXT PRESENTATION
    # ----------------------------
    def present_terms_in_text(
        self,
        text: str,
        enriched_terms: List[Dict[str, Any]],
        show_term: bool = True,
        show_natural_form: bool = False,
        show_explanation: bool = False,
        show_usecase: bool = False,
    ) -> str:
        sorted_terms = sorted(enriched_terms, key=lambda t: -len(t.get("id", "")))

        for term in sorted_terms:
            term_id = term.get("id", "")
            if not term_id or term_id not in text:
                continue

            pieces = []
            if show_term and term.get("term"):
                pieces.append(term["term"])
            if show_natural_form and term.get("natural_form"):
                pieces.append(term["natural_form"])
            if show_explanation and term.get("explanation"):
                pieces.append(f"({term['explanation']})")
            if show_usecase and term.get("usecase"):
                pieces.append(f"[{term['usecase']}]")

            replacement = " ".join(p for p in pieces if p) or term_id
            text = text.replace(term_id, replacement)

        return text

    def present_terms_in_section(self, section: Dict, enriched_terms: List[Dict[str, Any]], **kwargs) -> Dict:
        text = section.get("indexed_text", "")
        section_terms = [t for t in enriched_terms if t.get("id", "") in text]
        section["section_text_with_terms"] = self.present_terms_in_text(text, section_terms, **kwargs)
        return section

    def present_terms_in_chunks(self, section: Dict, enriched_terms: List[Dict[str, Any]], **kwargs) -> Dict:
        chunks = section.get("section_chunks_text_indexed", [])
        for chunk in chunks:
            text = chunk.get("chunk_text", "")
            chunk_terms = [t for t in enriched_terms if t.get("id", "") in text]
            chunk["chunk_text_with_terms"] = self.present_terms_in_text(text, chunk_terms, **kwargs)
        section["section_chunks_text_indexed"] = chunks
        return section

    # ----------------------------
    # SQL-based context enrichment (unchanged logic, improved citation mapping)
    # ----------------------------
    def _get_paper_metadata(self, paper_id: int) -> Optional[Dict[str, Any]]:
        try:
            with self.db.get_cursor() as cur:
                cur.execute(
                    """
                    SELECT arxiv_id, title, authors, abstract
                    FROM papers
                    WHERE paper_id = %s
                    """,
                    (paper_id,),
                )
                return cur.fetchone()
        except Exception as e:
            logger.error(f"Error fetching paper metadata: {e}")
            return None

    def _get_related_equations(self, section_id: int) -> List[Dict[str, Any]]:
        try:
            with self.db.get_cursor() as cur:
                cur.execute(
                    """
                    SELECT latex, natural_form, explanation
                    FROM equations
                    WHERE section_id = %s
                    LIMIT 5
                    """,
                    (section_id,),
                )
                return cur.fetchall()
        except Exception as e:
            logger.error(f"Error fetching equations: {e}")
            return []

    def _get_related_tables(self, section_id: int) -> List[Dict[str, Any]]:
        try:
            with self.db.get_cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT t.table_number, t.caption, t.header
                    FROM hep_tables t
                    JOIN cross_references cr ON cr.target_id = t.table_id
                    WHERE cr.source_type = 'section'
                      AND cr.source_id = %s
                      AND cr.target_type = 'table'
                    LIMIT 3
                    """,
                    (section_id,),
                )
                return cur.fetchall()
        except Exception as e:
            logger.error(f"Error fetching tables: {e}")
            return []

    def _get_related_figures(self, section_id: int) -> List[Dict[str, Any]]:
        try:
            with self.db.get_cursor() as cur:
                cur.execute(
                    """
                    SELECT f.figure_number, f.caption, f.observable, f.y_variables
                    FROM hep_figures f
                    JOIN cross_references cr ON cr.target_id = f.figure_id
                    WHERE cr.source_type = 'section'
                      AND cr.source_id = %s
                      AND cr.target_type = 'figure'
                    LIMIT 3
                    """,
                    (section_id,),
                )
                return cur.fetchall()
        except Exception as e:
            logger.error(f"Error fetching figures: {e}")
            return []

    def _format_equations(self, equations: List[Dict]) -> str:
        if not equations:
            return "None"
        formatted = []
        for eq in equations[:3]:
            latex = eq.get("latex", "")
            natural = eq.get("natural_form", "")
            if latex and natural:
                formatted.append(f"  - {latex} ({natural})")
            elif latex:
                formatted.append(f"  - {latex}")
        return "\n".join(formatted) if formatted else "None"

    def _format_tables(self, tables: List[Dict]) -> str:
        if not tables:
            return "None"
        formatted = []
        for tbl in tables:
            num = tbl.get("table_number", "")
            cap = (tbl.get("caption", "") or "")[:100]
            if num and cap:
                formatted.append(f"  - Table {num}: {cap}...")
            elif cap:
                formatted.append(f"  - {cap}...")
        return "\n".join(formatted) if formatted else "None"

    def _format_figures(self, figures: List[Dict]) -> str:
        if not figures:
            return "None"
        formatted = []
        for fig in figures:
            num = fig.get("figure_number", "")
            obs = fig.get("observable", "")
            cap = (fig.get("caption", "") or "")[:80]
            if num and obs:
                formatted.append(f"  - Figure {num}: {obs}")
            elif num and cap:
                formatted.append(f"  - Figure {num}: {cap}...")
        return "\n".join(formatted) if formatted else "None"

    def _enrich_context_with_sql(self, question: str, retrieved_sections: List[Dict[str, Any]]) -> str:
        """
        Builds context with explicit citation mapping:
        - Source 1 is always citation [1]
        - Source 2 -> [2], Source 3 -> [3]
        """
        enriched_parts = []
        paper_cache = {}
        self._paper_section_map = {}

        for i, sec in enumerate(retrieved_sections[:3], 1):
            section_id = sec.get("section_id")
            paper_id = sec.get("paper_id")
            section_title = sec.get("title", "Untitled")

            if paper_id:
                self._paper_section_map.setdefault(paper_id, [])
                self._paper_section_map[paper_id].append(section_title)

            if paper_id and paper_id not in paper_cache:
                paper_info = self._get_paper_metadata(paper_id)
                if paper_info:
                    paper_cache[paper_id] = paper_info

            paper_info = paper_cache.get(paper_id, {}) or {}

            # Explicit [i] mapping embedded into context
            context_block = f"""[${i}] SOURCE {i} (Use citation [{i}] for claims supported by this source)
Paper: {paper_info.get('title', 'Unknown')} (arXiv:{paper_info.get('arxiv_id', 'N/A')})
Section: {section_title}
Content: {sec.get('content', '')[:800]}"""

            if section_id and self.cache_db:
                equations = self._get_related_equations(section_id)
                if equations:
                    context_block += f"\nRelated Equations:\n{self._format_equations(equations)}"

                tables = self._get_related_tables(section_id)
                if tables:
                    context_block += f"\nRelated Tables:\n{self._format_tables(tables)}"

                figures = self._get_related_figures(section_id)
                if figures:
                    context_block += f"\nRelated Figures:\n{self._format_figures(figures)}"

            enriched_parts.append(context_block)

        # Replace [$i] with [i] safely (so it doesn't look like LaTeX)
        enriched = "\n\n" + ("─" * 60) + "\n\n" + "\n\n".join(enriched_parts)
        enriched = enriched.replace("[${", "[").replace("}]", "]")
        return enriched

    def _build_citations(self, retrieved_sections: List[Dict[str, Any]]) -> str:
        """
        Build citation list aligned with [1],[2],[3] used in the answer:
        [1] corresponds to first context source, etc.
        """
        # Map first 3 sources to their paper metadata
        citations = []
        paper_cache = {}

        for i, sec in enumerate(retrieved_sections[:3], 1):
            paper_id = sec.get("paper_id")
            section_title = sec.get("title", "Section")

            if paper_id:
                if paper_id not in paper_cache:
                    paper_info = self._get_paper_metadata(paper_id)
                    if paper_info:
                        paper_cache[paper_id] = {"info": paper_info, "sections": [section_title], "first_idx": i}
                else:
                    if section_title not in paper_cache[paper_id]["sections"]:
                        paper_cache[paper_id]["sections"].append(section_title)

            # If no paper_id, still include a minimal citation
            if not paper_id:
                citations.append(f"[{i}] Unknown paper (no paper_id) — Section: {section_title}")

        # Now format known papers grouped, but keep their first_idx to align with [i]
        items = sorted(paper_cache.items(), key=lambda kv: kv[1].get("first_idx", 999))

        for _, data in items:
            idx = data.get("first_idx", 1)
            paper_info = data["info"]
            sections = data.get("sections", [])

            citation = f"[{idx}] {paper_info.get('title', 'Unknown Title')}"
            arxiv_id = paper_info.get("arxiv_id")
            if arxiv_id:
                citation += f" (arXiv:{arxiv_id})"

            if sections:
                section_str = ", ".join(sections[:3])
                if len(sections) > 3:
                    section_str += f" (+{len(sections) - 3} more)"
                citation += f"\n    Sections: {section_str}"

            citations.append(citation)

        return "\n\nSources:\n" + "\n".join(citations) if citations else ""

    # ----------------------------
    # Re-ranking (kept)
    # ----------------------------
    def _rerank_sections(self, question: str, sections: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        if len(sections) <= top_k:
            return sections

        logger.debug(f"Re-ranking {len(sections)} sections for question: {question[:50]}...")

        sections_text = ""
        for i, sec in enumerate(sections, 1):
            title = sec.get("title", "Untitled")
            content = sec.get("content", "")[:300]
            sections_text += f"\n[{i}]\nTitle: {title}\nContent: {content}...\n"

        prompt = f"""You are a relevance scoring expert. Given a user question and a list of text sections, score each section's relevance to answering the question.

User Question:
{question}

Sections to Score:
{sections_text}

Instructions:
1) For each section, assign a relevance score from 0-10
2) Return ONLY a JSON object with section numbers as keys and scores as values
Example: {{"1": 9, "2": 3, "3": 7}}

Relevance Scores (JSON only):"""

        try:
            response = self.ollama.generate(model="llama3.2", prompt=prompt, options={"temperature": 0.1})

            if isinstance(response, dict):
                answer = response.get("response", str(response))
            elif hasattr(response, "response"):
                answer = response.response
            else:
                answer = str(response)

            answer = answer.strip()
            if "```" in answer:
                parts = answer.split("```")
                if len(parts) >= 3:
                    answer = parts[1]
                    answer = re.sub(r"^\s*json\s*\n", "", answer, flags=re.IGNORECASE).strip()

            scores = json.loads(answer)

            scored_sections = []
            for i, sec in enumerate(sections, 1):
                score = scores.get(str(i), 0)
                sec["relevance_score"] = score
                scored_sections.append(sec)

            scored_sections.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            return scored_sections[:top_k]

        except Exception as e:
            logger.warning(f"Re-ranking failed ({e}). Using original order.")
            return sections[:top_k]

    # ----------------------------
    # Answer validation (kept)
    # ----------------------------
    def _validate_answer(self, question: str, answer: str, context: str) -> Dict[str, Any]:
        validation_prompt = f"""You are a scientific accuracy validator for particle physics answers.

User Question:
{question}

Generated Answer:
{answer}

Source Context:
{context[:1500]}...

Validation Task:
Check:
1) factual errors vs context
2) missing units
3) hallucination (not in context)
4) citation errors: [1],[2],[3] must correspond to Source 1/2/3
5) technical errors

Output JSON only:
{{
  "is_valid": true/false,
  "issues": ["..."],
  "corrected_answer": "..."
}}

Rules:
- If correct: {{"is_valid": true, "issues": [], "corrected_answer": ""}}
- Keep corrections minimal

Validation Result (JSON only):"""

        try:
            response = self.ollama.generate(model="llama3.2", prompt=validation_prompt, options={"temperature": 0.1})

            if isinstance(response, dict):
                result = response.get("response", str(response))
            elif hasattr(response, "response"):
                result = response.response
            else:
                result = str(response)

            result = result.strip()
            if "```" in result:
                parts = result.split("```")
                if len(parts) >= 3:
                    result = parts[1]
                    result = re.sub(r"^\s*json\s*\n", "", result, flags=re.IGNORECASE).strip()

            return json.loads(result)

        except Exception as e:
            logger.warning(f"Validation failed ({e}). Skipping validation.")
            return {"is_valid": True, "issues": [], "corrected_answer": ""}

    # ----------------------------
    # QUESTION ANSWERING (citation mapping improved)
    # ----------------------------
    def answer_terminology_question(
        self,
        question: str,
        retrieved_sections: List[Dict[str, Any]],
        use_sql_enrichment: bool = True,
        use_reranking: bool = True,
        use_validation: bool = True,
    ) -> str:
        logger.info(f"Answering question: {question[:50]}...")

        if use_reranking and len(retrieved_sections) > 3:
            retrieved_sections = self._rerank_sections(question, retrieved_sections, top_k=5)
            logger.debug("Using top 5 re-ranked sections")

        if use_sql_enrichment and self.cache_db:
            context = self._enrich_context_with_sql(question, retrieved_sections)
        else:
            # fallback context with explicit [i]
            context_parts = []
            for i, sec in enumerate(retrieved_sections[:3], 1):
                context_parts.append(
                    f"[{i}] SOURCE {i}\nTitle: {sec.get('title','Section')}\nContent: {sec.get('content','')[:800]}"
                )
            context = "\n\n".join(context_parts)

        prompt = f"""You are a world-class particle physics expert assistant. Answer strictly using ONLY the provided sources.

User Question:
{question}

Context Sources:
{context}

Critical Instructions:
1) Length: 3-5 sentences (~150-200 words)
2) Units are MANDATORY (GeV, TeV, pb, fb^-1, etc.)
3) Citation mapping is STRICT:
   - Use [1] ONLY for claims supported by SOURCE 1
   - Use [2] ONLY for claims supported by SOURCE 2
   - Use [3] ONLY for claims supported by SOURCE 3
4) Use plain text math (no LaTeX)
5) If context insufficient, say what's missing (do not guess)

Answer:"""

        try:
            response = self.ollama.generate(model="llama3.2", prompt=prompt, options={"temperature": 0.15})

            if isinstance(response, dict):
                answer = response.get("response", str(response))
            elif hasattr(response, "response"):
                answer = response.response
            else:
                answer = str(response)

            answer = (answer or "").strip()

            if use_validation:
                validation = self._validate_answer(question, answer, context)
                if not validation.get("is_valid", True):
                    corrected = validation.get("corrected_answer", "")
                    if corrected:
                        logger.info(f"🔧 Answer auto-corrected. Issues: {validation.get('issues')}")
                        answer = corrected

            citations = self._build_citations(retrieved_sections)
            logger.info(f"✅ Answer generated ({len(answer)} chars)")
            return answer + citations

        except Exception as e:
            logger.error(f"❌ Question answering failed: {e}")
            return "I apologize, but I'm unable to answer that question at the moment. Please try rephrasing or ask about a different topic."


# Singleton instance (optional)
#
# Import-time agent creation makes offline tooling/testing hard because it
# implicitly requires DB + Ollama. We keep the singleton for convenience but
# allow disabling it via env var.
terminologist_agent = None


def get_terminologist_agent() -> "TerminologistAgent":
    """Return a lazily-initialized singleton TerminologistAgent."""
    global terminologist_agent
    if terminologist_agent is None:
        terminologist_agent = TerminologistAgent()
    return terminologist_agent


if not os.getenv("HEP_COPILOT_DISABLE_SINGLETONS"):
    try:
        terminologist_agent = TerminologistAgent()
    except Exception as e:
        logger.warning(f"TerminologistAgent singleton init skipped: {e}")
        terminologist_agent = None


# Convenience function
def explain_hep_term(term: str, context: str = "", paper_id: Optional[int] = None, section_id: Optional[int] = None) -> Dict[str, Any]:
    agent = get_terminologist_agent()
    return agent.explain_term(term, context, paper_id=paper_id, section_id=section_id)


"""
OPTIONAL DB MIGRATION (PostgreSQL)
---------------------------------
If you want DB to fully support context-aware caching, run something like:

ALTER TABLE extracted_terms
  ADD COLUMN IF NOT EXISTS context_hash TEXT;

-- If term was unique before, you may need to drop old constraint first:
-- ALTER TABLE extracted_terms DROP CONSTRAINT IF EXISTS extracted_terms_term_key;

CREATE UNIQUE INDEX IF NOT EXISTS extracted_terms_term_context_hash_uidx
  ON extracted_terms(term, context_hash);

-- (Optional but recommended)
CREATE INDEX IF NOT EXISTS extracted_terms_updated_at_idx
  ON extracted_terms(updated_at);

Note:
- Code is backward compatible: if you don't migrate, it will keep using term-only caching.
"""
