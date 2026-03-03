"""
Graph Agent - HEP figure/plot analysis and data extraction
Adapted from phase_3/graph_agent/graph_agent.py
Performs hybrid retrieval, SQL generation, and visual data interpretation
"""

import os
import re
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple

from config.ollama_client import get_ollama_client
from utils.logger import logger
from utils.embeddings import get_embedding_model
from utils.observable_guard import (
    check_observable_consistency,
    filter_consistent_figures,
    ConsistencyResult,
)


# Figure reference parser (e.g., "figure 2", "figure 3 left")
FIG_RE = re.compile(r"figure\s*([0-9]+)(?:\s*(left|right))?", re.I)


def parse_figure_reference(question: str) -> Optional[Dict[str, Any]]:
    """
    Parse explicit figure reference from question
    
    Args:
        question: User question
    
    Returns:
        {'number': int, 'panel': str} or None
    
    Example:
        "What does figure 2 show?" → {'number': 2, 'panel': None}
        "figure 3 left panel" → {'number': 3, 'panel': 'left'}
    """
    m = FIG_RE.search(question)
    if not m:
        return None
    return {
        "number": int(m.group(1)),
        "panel": m.group(2).lower() if m.group(2) else None
    }


class GraphAgent:
    """
    Expert agent for HEP figure/graph analysis
    
    Responsibilities:
    - Retrieve relevant figures using hybrid search (vector + BM25)
    - Generate SQL queries to extract bin-level data from hep_bins
    - Interpret plots and data visualizations
    - Answer questions about experimental results shown in figures
    """
    
    def __init__(self, ollama_client=None):
        """
        Initialize Graph Agent
        
        Args:
            ollama_client: Ollama client instance (optional)
        """
        self.ollama = ollama_client or get_ollama_client()
        self.embed_model = None
        if os.getenv("HEP_COPILOT_DISABLE_EMBEDDINGS", "0") != "1":
            self.embed_model = get_embedding_model()
        from database.db_manager import DatabaseManager
        self.db = DatabaseManager()
        logger.info("✅ GraphAgent initialized (Ollama backend + pgvector)")
    
    # ═══════════════════════════════════════════════════════════════════
    # FIGURE RETRIEVAL
    # ═══════════════════════════════════════════════════════════════════

    def _lexical_rerank_figures(self, *, question: str, figures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deterministic reranker to de-noise retrieval for HEPData/CSV tables.

        BM25 can be overly broad for common words (Z, jet, events). This reranker boosts:
        - explicit "Table N" references
        - jet-multiplicity hints (>=1 vs >=2)
        - key phrases like "Delta Phi" and "leading jet" vs "dijet"
        """
        if not figures:
            return figures

        q_raw = (question or "").strip()
        q = q_raw.lower()
        q = (
            q.replace("Δ", "delta")
            .replace("δ", "delta")
            .replace("φ", "phi")
            .replace("Φ", "phi")
            .replace("σ", "sigma")
            .replace("≥", ">=")
        )

        import re

        m_table = re.search(r"\btable\s*(\d{1,3})\b", q)
        wanted_table = int(m_table.group(1)) if m_table else None

        # Heuristic jet multiplicity: look for >= 1 / >= 2
        wants_ge_1 = bool(re.search(r">=\s*1\s*jet", q))
        wants_ge_2 = bool(re.search(r">=\s*2\s*jet", q))

        tokens = []
        for t in [
            "delta phi",
            "deltaphi",
            "leading jet",
            "first leading jet",
            "dijet",
            "z boson",
        ]:
            if t in q:
                tokens.append(t)

        def _text_for(fig: Dict[str, Any]) -> str:
            parts = [
                str(fig.get("caption") or ""),
                str(fig.get("observable") or ""),
                str(fig.get("label") or ""),
                str(fig.get("metadata") or ""),
            ]
            s = "\n".join(parts).lower()
            s = s.replace("≥", ">=")
            return s

        def _score(fig: Dict[str, Any]) -> int:
            s = _text_for(fig)
            md = fig.get("metadata") if isinstance(fig.get("metadata"), dict) else {}

            score = 0

            # Strong boost for explicit Table N (CSV ingest stores table_number).
            if wanted_table is not None:
                try:
                    tno = md.get("table_number")
                    if isinstance(tno, int) and tno == wanted_table:
                        score += 50
                    # Also match TableN.csv
                    if f"table{wanted_table}.csv" in s:
                        score += 40
                except Exception:
                    pass

            # Boost jet multiplicity matching
            if wants_ge_1:
                if ">= 1 jet" in s or ">=1 jet" in s or ">= 1 jets" in s or ">=1 jets" in s:
                    score += 20
                if ">= 2 jet" in s or ">=2 jet" in s or ">= 2 jets" in s or ">=2 jets" in s:
                    score -= 10
            if wants_ge_2:
                if ">= 2 jet" in s or ">=2 jet" in s or ">= 2 jets" in s or ">=2 jets" in s:
                    score += 20

            # Phrase boosts
            if "delta phi" in q or "deltaphi" in q:
                if "delta phi" in s or "deltaphi" in s:
                    score += 15
            if "leading jet" in q:
                if "leading jet" in s or "first leading jet" in s:
                    score += 15
                if "dijet" in s:
                    score -= 5

            for t in tokens:
                if t in s:
                    score += 3

            return score

        scored = []
        for fig in figures:
            fig2 = dict(fig)
            fig2["lex_score"] = _score(fig)
            scored.append(fig2)

        scored.sort(key=lambda r: (r.get("lex_score", 0), r.get("rrf_score", 0) or 0, r.get("bm25_score", 0) or 0, r.get("similarity", 0) or 0), reverse=True)
        return scored

    def _resolve_explicit_table_reference(self, *, question: str, paper_id: Optional[Any]) -> Optional[Dict[str, Any]]:
        """If the question explicitly references a HEPData CSV table (e.g. 'Table 1'), fetch it directly.

        This prevents top_k truncation or noisy BM25 scores from selecting a wrong-but-similar table.
        """
        if not question or not paper_id:
            return None
        
        # Resolve paper_id to integer
        resolved_paper_id = self.db.resolve_paper_id(paper_id)
        if not resolved_paper_id:
            return None

        import re

        q = question.lower().replace("≥", ">=")
        m = re.search(r"\btable\s*(\d{1,3})\b", q)
        if not m:
            return None
        table_number = int(m.group(1))

        # Our CSV ingest stores both table_number and table_csv in metadata.
        rows = self.db.execute_query(
            """
            SELECT figure_id, figure_number, caption, graphics_path, metadata
            FROM hep_figures
            WHERE paper_id = %s
              AND (metadata->>'source') = 'hepdata'
              AND (
                    (metadata->>'table_number') = %s
                 OR (metadata->>'table_csv') = %s
              )
            ORDER BY figure_id ASC
            LIMIT 1
            """,
            (resolved_paper_id, str(table_number), f"Table{table_number}.csv"),
        )
        if not rows:
            return None

        fig = dict(rows[0])
        # Normalize metadata to dict
        if not isinstance(fig.get("metadata"), dict):
            fig["metadata"] = {}
        fig["retrieval_mode"] = "explicit_table"
        fig["rrf_score"] = 1.0
        return fig
    
    def search_figures(
        self,
        question: str,
        top_k: int = 5,
        paper_id: Optional[Any] = None,
        apply_observable_guard: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Hybrid search for relevant figures with physics consistency guard.
        
        Args:
            question: User question
            top_k: Number of results
            paper_id: Filter by paper (optional) - accepts int, string, inspire ID, arxiv ID
            apply_observable_guard: If True, filter out physics-inconsistent figures
        
        Returns:
            Tuple of (figures, rejection_reasons)
            - figures: List of figure dictionaries with similarity scores
            - rejection_reasons: List of reasons why some figures were rejected
        """
        rejection_reasons: List[str] = []
        
        # Resolve paper_id to integer (handles "ins123456", "arXiv:1234.5678", etc.)
        if paper_id is not None:
            paper_id = self.db.resolve_paper_id(paper_id)
        
        # Check for explicit figure reference (e.g., "figure 2")
        fig_ref = parse_figure_reference(question)
        if fig_ref:
            logger.info(f"Explicit figure reference detected: Figure {fig_ref['number']}")
            # Search by figure number
            figures = self._search_by_figure_number(
                fig_ref['number'],
                fig_ref['panel'],
                paper_id
            )
            # Even explicit references go through observable guard
            if apply_observable_guard and figures:
                figures, rejection_reasons = filter_consistent_figures(question, figures, reject_critical=True)
            return figures, rejection_reasons
        
        # Hybrid search: vector + BM25
        explicit = self._resolve_explicit_table_reference(question=question, paper_id=paper_id)
        if explicit:
            # Include hybrid hits as secondary context, but keep explicit first.
            hits = self._hybrid_search_figures(question, max(top_k, 10), paper_id) or []
            merged = [explicit] + [h for h in hits if h.get("figure_id") != explicit.get("figure_id")]
            figures = self._lexical_rerank_figures(question=question, figures=merged)[:top_k]
            
            # Apply observable guard
            if apply_observable_guard and figures:
                figures, rejection_reasons = filter_consistent_figures(question, figures, reject_critical=True)
                if rejection_reasons:
                    logger.warning(f"🛑 Observable guard rejected {len(rejection_reasons)} figures")
            return figures, rejection_reasons

        hits = self._hybrid_search_figures(question, top_k, paper_id)
        if hits:
            figures = self._lexical_rerank_figures(question=question, figures=hits)
            
            # Apply observable guard
            if apply_observable_guard and figures:
                figures, rejection_reasons = filter_consistent_figures(question, figures, reject_critical=True)
                if rejection_reasons:
                    logger.warning(f"🛑 Observable guard rejected {len(rejection_reasons)} figures")
            return figures, rejection_reasons

        # Fallback: if search yields nothing, return recent figures for the paper
        with self.db.get_cursor() as cur:
            if paper_id:
                cur.execute(
                    """
                    SELECT figure_id, figure_number, caption, label, observable, y_variables, qualifiers, metadata, section_summary
                    FROM hep_figures
                    WHERE paper_id = %s
                    ORDER BY figure_id DESC
                    LIMIT %s
                    """,
                    (paper_id, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT figure_id, figure_number, caption, label, observable, y_variables, qualifiers, metadata, section_summary
                    FROM hep_figures
                    ORDER BY figure_id DESC
                    LIMIT %s
                    """,
                    (top_k,),
                )
            fallback_figures = cur.fetchall() or []
            
            # Apply observable guard even to fallback results
            if apply_observable_guard and fallback_figures:
                fallback_figures, rejection_reasons = filter_consistent_figures(
                    question, fallback_figures, reject_critical=True
                )
            
            return fallback_figures, rejection_reasons
    
    def _search_by_figure_number(
        self,
        number: int,
        panel: Optional[str],
        paper_id: Optional[int]
    ) -> List[Dict[str, Any]]:
        """Search figures by explicit number"""
        with self.db.get_cursor() as cur:
            if paper_id:
                sql = """
                    SELECT * FROM hep_figures
                    WHERE figure_number = %s AND paper_id = %s
                    LIMIT 5
                """
                cur.execute(sql, (str(number), paper_id))
            else:
                sql = """
                    SELECT * FROM hep_figures
                    WHERE figure_number = %s
                    LIMIT 5
                """
                cur.execute(sql, (str(number),))
            
            results = cur.fetchall()
            
            # Filter by panel if specified
            if panel and results:
                results = [
                    r for r in results
                    if panel.lower() in r.get('caption', '').lower()
                ]
            
            return results
    
    def _hybrid_search_figures(
        self,
        question: str,
        top_k: int,
        paper_id: Optional[int]
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining vector similarity and BM25
        
        Strategy:
        1. Dense vector search (semantic)
        2. Sparse BM25 search (keyword)
        3. Reciprocal Rank Fusion (RRF) to combine
        """
        # 1. Vector search (optional)
        vector_results = []
        if self.embed_model is not None:
            query_embedding = self.embed_model.embed(question)

            with self.db.get_cursor() as cur:
                if paper_id:
                    sql = """
                        SELECT 
                            figure_id, paper_id, figure_number, caption, label,
                            observable, y_variables, qualifiers, metadata,
                            1 - (embedding <=> %s::vector) AS similarity
                        FROM hep_figures
                        WHERE paper_id = %s AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    params = (query_embedding.tolist(), paper_id, query_embedding.tolist(), top_k * 2)
                else:
                    sql = """
                        SELECT 
                            figure_id, paper_id, figure_number, caption, label,
                            observable, y_variables, qualifiers, metadata,
                            1 - (embedding <=> %s::vector) AS similarity
                        FROM hep_figures
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    params = (query_embedding.tolist(), query_embedding.tolist(), top_k * 2)
                
                cur.execute(sql, params)
                vector_results = cur.fetchall()
        
        # 2. BM25 search
        with self.db.get_cursor() as cur:
            if paper_id:
                sql = """
                    SELECT 
                        figure_id, paper_id, figure_number, caption, label,
                        observable, y_variables, qualifiers, metadata,
                        ts_rank_cd(search_text, plainto_tsquery('english', %s)) AS bm25_score
                    FROM hep_figures
                    WHERE paper_id = %s AND search_text @@ plainto_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                """
                params = (question, paper_id, question, top_k * 2)
            else:
                sql = """
                    SELECT 
                        figure_id, paper_id, figure_number, caption, label,
                        observable, y_variables, qualifiers, metadata,
                        ts_rank_cd(search_text, plainto_tsquery('english', %s)) AS bm25_score
                    FROM hep_figures
                    WHERE search_text @@ plainto_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                """
                params = (question, question, top_k * 2)
            
            cur.execute(sql, params)
            bm25_results = cur.fetchall()

        # 2b. Fallback lexical search (ILIKE) for cases where BM25/search_text isn't populated
        # (e.g., some ingest paths only fill caption/observable/metadata).
        if not bm25_results:
            import re

            q_raw = (question or '').strip()
            # Extract a small set of keyword-ish tokens to use with ILIKE.
            tokens = [t for t in re.split(r"[^A-Za-z0-9+/_.-]+", q_raw) if len(t) >= 4]
            # Keep stable, deduped order.
            seen = set()
            terms: List[str] = []
            for t in tokens:
                tl = t.lower()
                if tl in seen:
                    continue
                seen.add(tl)
                terms.append(t)
                if len(terms) >= 6:
                    break
            if not terms and q_raw:
                terms = [q_raw[:40]]

            with self.db.get_cursor() as cur:
                if paper_id:
                    # Build an OR clause for up to 6 terms.
                    likes = [f"%{t}%" for t in terms]
                    or_clause = " OR ".join(["caption ILIKE %s", "observable ILIKE %s", "(metadata::text) ILIKE %s"] * len(likes))

                    # Simple relevance score: count keyword hits (caption/observable weighted higher than metadata).
                    score_terms: List[str] = []
                    for _ in likes:
                        score_terms.append("(CASE WHEN caption ILIKE %s THEN 3 ELSE 0 END)")
                        score_terms.append("(CASE WHEN observable ILIKE %s THEN 4 ELSE 0 END)")
                        score_terms.append("(CASE WHEN (metadata::text) ILIKE %s THEN 1 ELSE 0 END)")
                    score_expr = " + ".join(score_terms) if score_terms else "0"

                    score_params: List[Any] = []
                    for lk in likes:
                        score_params.extend([lk, lk, lk])

                    where_params: List[Any] = []
                    for lk in likes:
                        where_params.extend([lk, lk, lk])

                    # NOTE: param order must match placeholder order in SQL.
                    params: List[Any] = []
                    params.extend(score_params)
                    params.append(paper_id)
                    params.extend(where_params)
                    params.append(top_k * 2)

                    cur.execute(
                        f"""
                        SELECT figure_id, figure_number, caption, label,
                               observable, y_variables, qualifiers, metadata,
                               ({score_expr}) AS ilike_score
                        FROM hep_figures
                        WHERE paper_id = %s AND ({or_clause})
                        ORDER BY ilike_score DESC, figure_id DESC
                        LIMIT %s
                        """,
                        tuple(params),
                    )
                else:
                    likes = [f"%{t}%" for t in terms]
                    or_clause = " OR ".join(["caption ILIKE %s", "observable ILIKE %s", "(metadata::text) ILIKE %s"] * len(likes))
                    score_terms2: List[str] = []
                    for _ in likes:
                        score_terms2.append("(CASE WHEN caption ILIKE %s THEN 3 ELSE 0 END)")
                        score_terms2.append("(CASE WHEN observable ILIKE %s THEN 4 ELSE 0 END)")
                        score_terms2.append("(CASE WHEN (metadata::text) ILIKE %s THEN 1 ELSE 0 END)")
                    score_expr2 = " + ".join(score_terms2) if score_terms2 else "0"

                    score_params2: List[Any] = []
                    for lk in likes:
                        score_params2.extend([lk, lk, lk])

                    where_params2: List[Any] = []
                    for lk in likes:
                        where_params2.extend([lk, lk, lk])

                    params2: List[Any] = []
                    params2.extend(score_params2)
                    params2.extend(where_params2)
                    params2.append(top_k * 2)

                    cur.execute(
                        f"""
                        SELECT figure_id, figure_number, caption, label,
                               observable, y_variables, qualifiers, metadata,
                               ({score_expr2}) AS ilike_score
                        FROM hep_figures
                        WHERE {or_clause}
                        ORDER BY ilike_score DESC, figure_id DESC
                        LIMIT %s
                        """,
                        tuple(params2),
                    )
                bm25_results = cur.fetchall() or []
        
        # 3. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results, k=top_k)
        
        logger.info(f"Figure search: {len(fused)} results (vector: {len(vector_results)}, BM25: {len(bm25_results)})")
        return fused
    
    def _reciprocal_rank_fusion(self,dense_hits: List[Dict[str, Any]],sparse_hits: List[Dict[str, Any]],k: int = 5,alpha: int = 60) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion (RRF) to combine rankings.

        score(fig_id) = Σ_lists 1/(alpha + rank)
        """
        if not dense_hits and not sparse_hits:
            return []

        score_map: Dict[int, float] = {}
        meta_map: Dict[int, Dict[str, Any]] = {}
        sources_map: Dict[int, set] = {}

        def _add(hit: Dict[str, Any], rank: int, source: str) -> None:
            fig_id = hit.get('figure_id')
            if fig_id is None:
                return
            score_map[fig_id] = score_map.get(fig_id, 0.0) + 1.0 / (alpha + rank)
            sources_map.setdefault(fig_id, set()).add(source)
            # Keep the first metadata we saw (dense tends to include similarity)
            if fig_id not in meta_map:
                meta_map[fig_id] = dict(hit)

        for rank, hit in enumerate(dense_hits, 1):
            _add(hit, rank, 'dense')

        for rank, hit in enumerate(sparse_hits, 1):
            _add(hit, rank, 'sparse')

        ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)[:k]

        fused: List[Dict[str, Any]] = []
        for fig_id, score in ranked:
            item = dict(meta_map.get(fig_id, {'figure_id': fig_id}))
            item['rrf_score'] = float(score)
            item['retrieval_mode'] = 'rrf'
            item['retrieval_sources'] = sorted(list(sources_map.get(fig_id, set())))
            fused.append(item)

        # Enrich results with paper_id if missing
        fused = self._enrich_with_paper_ids(fused)
        return fused
    
    def _enrich_with_paper_ids(self, figures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add paper_id to figures if not present."""
        if not figures:
            return figures
        
        # Collect figure IDs that need paper_id
        needs_paper_id = [f['figure_id'] for f in figures if f.get('paper_id') is None]
        
        if not needs_paper_id:
            return figures
        
        # Fetch paper_ids from database
        with self.db.get_cursor() as cur:
            placeholders = ','.join(['%s'] * len(needs_paper_id))
            cur.execute(
                f"SELECT figure_id, paper_id FROM hep_figures WHERE figure_id IN ({placeholders})",
                tuple(needs_paper_id)
            )
            paper_map = {row['figure_id']: row['paper_id'] for row in cur.fetchall()}
        
        # Update figures
        for fig in figures:
            if fig.get('paper_id') is None:
                fig['paper_id'] = paper_map.get(fig['figure_id'])
        
        return figures
    
    # ═══════════════════════════════════════════════════════════════════
    # SQL GENERATION (for bin-level data extraction)
    # ═══════════════════════════════════════════════════════════════════
    
    def generate_sql_for_figure(self, question: str, figure: Dict[str, Any]) -> Optional[str]:
        """
        Generate SQL query to extract bin-level data from hep_bins
        
        Args:
            question: User question
            figure: Figure metadata dict
        
        Returns:
            SQL query string or None
        """
        figure_id = figure['figure_id']
        observable = figure.get('observable', '')
        y_variables = figure.get('y_variables', [])

        
        prompt = f"""Generate a PostgreSQL SELECT query to extract data from the hep_bins table.

**User Question:** {question}

**Figure Information:**
- Figure ID: {figure_id}
- Observable: {observable}
- Y Variables: {', '.join(y_variables) if y_variables else 'None'}

**Table Schema:**
```sql
CREATE TABLE hep_bins (
    bin_id SERIAL PRIMARY KEY,
    figure_id INTEGER,
    x_low DECIMAL,
    x_high DECIMAL,
    x_mid DECIMAL,
    y_value DECIMAL,
    y_error DECIMAL,
    bin_data JSONB
);
```

**Requirements:**
1. Filter by figure_id = {figure_id}
2. Select relevant columns based on the question
3. ALWAYS include y_error if available
4. Order results appropriately
5. Return ONLY the SQL query, no explanations

**Examples:**
- "Show me the data" → SELECT * FROM hep_bins WHERE figure_id = {figure_id} ORDER BY x_mid
- "What are the values above 100 GeV?" → SELECT * FROM hep_bins WHERE figure_id = {figure_id} AND x_mid > 100 ORDER BY x_mid

SQL Query:"""

        try:
            response = self.ollama.generate(model='llama3.2', prompt=prompt, options={'temperature': 0.1})
            # Extract response text
            sql_text = response['response'] if isinstance(response, dict) else response
            
            # Clean SQL
            sql = sql_text.strip()
            sql = sql.replace("```sql", "").replace("```", "").strip()
            
            # Validate it's a SELECT query
            if not sql.upper().startswith('SELECT'):
                logger.warning(f"Invalid SQL generated: {sql[:50]}")
                return None
            
            logger.info(f"Generated SQL: {sql[:100]}...")
            return sql
            
        except Exception as e:
            logger.error(f"SQL generation failed: {e}")
            return None
    
    def execute_sql(self, sql: str) -> List[Dict[str, Any]]:
        """Execute SQL query and return results"""
        try:
            with self.db.get_cursor() as cur:
                cur.execute(sql)
                results = cur.fetchall()
                logger.info(f"SQL executed: {len(results)} rows returned")
                return results
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return []

    def _fetch_bins_for_figure(self, figure_id: int, limit: int = 2000) -> List[Dict[str, Any]]:
        """Deterministically fetch bin data for a figure (avoids LLM-generated SQL)."""
        with self.db.get_cursor() as cur:
            cur.execute(
                """
                SELECT x_low, x_high, x_mid, y_value, y_error, bin_data
                FROM hep_bins
                WHERE figure_id = %s
                ORDER BY x_mid NULLS LAST
                LIMIT %s
                """,
                (int(figure_id), int(limit)),
            )
            return cur.fetchall() or []

    def _filter_bins_by_question(self, bins: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
        """Very small parser for common threshold questions (above/below X)."""
        if not bins:
            return []
        q = (question or '').lower()
        import re

        m = re.search(r"(above|over|greater than|>|at least)\s*([0-9]+(?:\.[0-9]+)?)", q)
        if m:
            thr = float(m.group(2))
            return [b for b in bins if b.get('x_mid') is not None and float(b['x_mid']) >= thr]

        m = re.search(r"(below|under|less than|<|at most)\s*([0-9]+(?:\.[0-9]+)?)", q)
        if m:
            thr = float(m.group(2))
            return [b for b in bins if b.get('x_mid') is not None and float(b['x_mid']) <= thr]

        return bins

    def _summarize_bins(self, bins: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not bins:
            return {"count": 0}

        xs = [float(b['x_mid']) for b in bins if b.get('x_mid') is not None]
        ys = [float(b['y_value']) for b in bins if b.get('y_value') is not None]

        out: Dict[str, Any] = {"count": len(bins)}
        if xs:
            out.update({"x_min": min(xs), "x_max": max(xs)})
        if ys:
            out.update({"y_min": min(ys), "y_max": max(ys)})

        # Deterministic trend hint (based on endpoints in x order)
        try:
            ordered = [b for b in bins if b.get('x_mid') is not None and b.get('y_value') is not None]
            ordered.sort(key=lambda b: float(b['x_mid']))
            if ordered:
                y_first = float(ordered[0]['y_value'])
                y_last = float(ordered[-1]['y_value'])
                out['y_at_x_min'] = y_first
                out['y_at_x_max'] = y_last
                if y_last > y_first:
                    out['trend'] = 'increasing'
                elif y_last < y_first:
                    out['trend'] = 'decreasing'
                else:
                    out['trend'] = 'flat'
        except Exception:
            pass
        return out

    def _pick_best_retrieved_figure(self, retrieved_figures: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
        """Pick the best candidate figure from retrieval results.

        Rationale: RRF can return several close matches; for numeric QA we prefer the
        figure whose caption/observable best matches the question.
        """
        if not retrieved_figures:
            return {}

        # If we have ilike_score from lexical fallback, prefer it.
        scored = [f for f in retrieved_figures if f.get('ilike_score') is not None]
        if scored:
            try:
                return max(scored, key=lambda f: float(f.get('ilike_score') or 0.0))
            except Exception:
                return scored[0]

        import re

        q = (question or '').lower()
        q_has_leading = 'leading jet' in q
        q_has_dijet = 'dijet' in q or 'di-jet' in q

        if q_has_leading:
            leading = [f for f in retrieved_figures if 'leading jet' in (str(f.get('caption') or '') + ' ' + str(f.get('observable') or '')).lower()]
            if leading:
                return leading[0]

        if q_has_dijet:
            dijet = [f for f in retrieved_figures if 'dijet' in (str(f.get('caption') or '') + ' ' + str(f.get('observable') or '')).lower()]
            if dijet:
                return dijet[0]

        q_tokens = {t for t in re.split(r"[^a-z0-9]+", q) if len(t) >= 4}

        def _score(fig: Dict[str, Any]) -> int:
            text = f"{fig.get('caption','')} {fig.get('observable','')}".lower()
            t_tokens = {t for t in re.split(r"[^a-z0-9]+", text) if len(t) >= 4}
            return len(q_tokens & t_tokens)

        return max(retrieved_figures, key=_score)

    def _find_best_hepdata_figure_for_query(self, *, paper_id: Optional[int], query: str, caption: str = "") -> Optional[Dict[str, Any]]:
        """Best-effort match a HEPData figure/table for numeric verification.

        This is used when the selected TeX figure has no bins attached. We try to find a
        HEPData-ingested table for the same paper that matches the question/caption.
        """
        if not paper_id:
            return None

        q = (query or '').strip()
        cap = (caption or '').strip()
        like_q = f"%{q[:120]}%" if q else "%"
        like_cap = f"%{cap[:120]}%" if cap else "%"

        try:
            rows = self.db.execute_query(
                """
                SELECT figure_id, paper_id, figure_number, caption, observable, metadata
                FROM hep_figures
                WHERE paper_id = %s
                  AND (metadata->>'source') = 'hepdata'
                  AND (
                    caption ILIKE %s OR
                    observable ILIKE %s OR
                    caption ILIKE %s OR
                    observable ILIKE %s
                  )
                ORDER BY figure_id DESC
                LIMIT 5
                """,
                (paper_id, like_q, like_q, like_cap, like_cap),
            )
            if rows:
                return rows[0]

            # Fallback: most recent hepdata figure for the paper.
            rows = self.db.execute_query(
                """
                SELECT figure_id, paper_id, figure_number, caption, observable, metadata
                FROM hep_figures
                WHERE paper_id = %s AND (metadata->>'source')='hepdata'
                ORDER BY figure_id DESC
                LIMIT 1
                """,
                (paper_id,),
            )
            return rows[0] if rows else None
        except Exception:
            return None

    def _vision_analyze(self, image_path: str, question: str) -> str:
        """Optional vision step via a vision-capable Ollama model (e.g., llava).

        Enabled by env var HEP_COPILOT_ENABLE_VISION=1.
        """
        if os.getenv('HEP_COPILOT_ENABLE_VISION', '0') != '1':
            return ""

        p = (image_path or '').strip()
        if not p:
            return ""

        p = os.path.abspath(p)

        # Many TeX repos keep figures as PDF; rasterize first page for vision.
        ext = os.path.splitext(p)[1].lower()
        if ext == '.pdf':
            p = self._pdf_to_png_first_page(p)
            if not p:
                return ""
            ext = os.path.splitext(p)[1].lower()

        if ext not in ['.png', '.jpg', '.jpeg']:
            return ""  # keep deterministic; PDF/SVG not supported here

        if not os.path.exists(p):
            return ""

        model = os.getenv('HEP_COPILOT_VISION_MODEL', 'llava')
        try:
            with open(p, 'rb') as f:
                img_bytes = f.read()

            prompt = (
                "You are a particle physics professor. Analyze the figure image.\n"
                "First, transcribe the legend entries EXACTLY as written (model/generator names, tunes).\n"
                "Then extract: axes labels+units, what each panel shows, and where any models deviate from data.\n"
                "If the figure includes BOTH absolute and area-normalized panels, explicitly state whether deviations are normalization-driven (absolute only) or shape-driven (also in area-normalized).\n"
                "If uncertain, say 'uncertain'. Keep it short and factual.\n\n"
                f"USER QUESTION: {question}\n"
            )

            resp = self.ollama.chat(
                model=model,
                messages=[
                    {
                        'role': 'user',
                        'content': prompt,
                        'images': [img_bytes],
                    }
                ],
                options={'temperature': 0.1},
            )
            msg = resp.get('message') or {}
            if isinstance(msg, dict):
                return (msg.get('content') or '').strip()
            return (getattr(msg, 'content', '') or '').strip()
        except Exception as e:
            logger.warning(f"Vision analysis skipped: {e}")
            return ""

    def _pdf_to_png_first_page(self, pdf_path: str) -> str:
        """Rasterize first page of a PDF into a PNG for vision models.

        Returns:
            Path to PNG (cached) or empty string if conversion unavailable.
        """
        try:
            import fitz  # PyMuPDF
        except Exception:
            logger.warning("Vision PDF rasterization requires PyMuPDF (pip install pymupdf)")
            return ""

        if not os.path.exists(pdf_path):
            return ""

        try:
            st = os.stat(pdf_path)
        except Exception:
            st = None

        cache_dir = os.path.join(os.path.dirname(__file__), '..', '.vision_cache')
        cache_dir = os.path.abspath(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)

        # Include scale in cache key so changes take effect.
        scale = float(os.getenv('HEP_COPILOT_VISION_PDF_SCALE', '4.0'))

        h = hashlib.sha256()
        h.update(pdf_path.encode('utf-8'))
        h.update(str(scale).encode('utf-8'))
        if st is not None:
            h.update(str(int(st.st_mtime)).encode('utf-8'))
            h.update(str(int(st.st_size)).encode('utf-8'))
        out_png = os.path.join(cache_dir, f"{h.hexdigest()}.png")

        if os.path.exists(out_png):
            return out_png

        try:
            doc = fitz.open(pdf_path)
            if doc.page_count < 1:
                return ""
            page = doc.load_page(0)

            # Higher resolution improves legend readability for vision.
            # Controlled via HEP_COPILOT_VISION_PDF_SCALE (default 4.0).
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(out_png)
            doc.close()
            return out_png
        except Exception as e:
            logger.warning(f"PDF rasterization failed: {e}")
            return ""
    
    # ═══════════════════════════════════════════════════════════════════
    # QUESTION ANSWERING
    # ═══════════════════════════════════════════════════════════════════
    
    def answer_figure_question(
        self,
        question: str,
        retrieved_figures: List[Dict[str, Any]],
        include_bin_data: bool = False
    ) -> Dict[str, Any]:
        """
        Answer user question about figures with structured claims.
        
        Args:
            question: User's question
            retrieved_figures: Relevant figures from search
            include_bin_data: Whether to fetch bin-level data
        
        Returns:
            Dict containing 'answer' and 'claims'
        """
        if not retrieved_figures:
            return {
                "answer": "I couldn't find any relevant figures for your question.",
                "claims": []
            }
        
        # Pick the best figure among retrieved candidates
        figure = self._pick_best_retrieved_figure(retrieved_figures, question) or retrieved_figures[0]
        
        # Build context
        context_parts = [
            f"Figure {figure.get('figure_number', 'N/A')}",
            f"Caption: {figure.get('caption', 'N/A')}",
            f"Observable: {figure.get('observable', 'N/A')}",
        ]
        
        # Vision analysis (first) (if local image exists)
        vision_text = ""
        img_path = figure.get('graphics_path') or ''
        if img_path:
            vision = self._vision_analyze(img_path, question)
            if vision:
                vision_text = vision

        # Deterministic bin data fetch/summarize (verification evidence; if requested)
        bin_data_text = ""
        bin_summary = {}
        matched_hepdata: Optional[Dict[str, Any]] = None
        if include_bin_data:
            bins = self._fetch_bins_for_figure(int(figure.get('figure_id')))
            if not bins:
                matched_hepdata = self._find_best_hepdata_figure_for_query(
                    paper_id=figure.get('paper_id'),
                    query=question,
                    caption=figure.get('caption') or "",
                )
                if matched_hepdata and matched_hepdata.get('figure_id'):
                    bins = self._fetch_bins_for_figure(int(matched_hepdata.get('figure_id')))

            bins = self._filter_bins_by_question(bins, question)
            bin_summary = self._summarize_bins(bins)
            if bins:
                bin_data_text = f"Data points ({len(bins)} bins; first 12 shown):\n"
                for row in bins[:12]:
                    bin_data_text += f"- x={row.get('x_mid', 'N/A')}, y={row.get('y_value', 'N/A')} ± {row.get('y_error', 'N/A')}\n"
        
        figure_info = "\n".join(context_parts)
        has_bins = bool(bin_summary and bin_summary.get('count', 0))
        bin_summary_text = str(bin_summary) if has_bins else "(no HEPData bin data available)"

        hepdata_note = ""
        if matched_hepdata and has_bins:
            md = matched_hepdata.get('metadata') or {}
            tno = None
            try:
                tno = (md.get('table_number') if isinstance(md, dict) else None) or (md.get('table_name') if isinstance(md, dict) else None)
            except Exception:
                tno = None
            hepdata_note = f"Matched HEPData table for verification: figure_id={matched_hepdata.get('figure_id')}, table={tno or 'unknown'}\n"

        prompt = f"""You are a particle physics expert assistant.

    USER QUESTION:
    {question}

    FIGURE METADATA (from paper/DB):
    {figure_info}

    STEP 1 — VISION INTERPRETATION (image-based; may be uncertain):
    {vision_text or '(vision unavailable or not applicable)'}

    STEP 2 — HEPDATA VERIFICATION (authoritative numeric data if present):
    {hepdata_note}Bin summary: {bin_summary_text}
    {bin_data_text or ''}

    INSTRUCTIONS:
    - Analyze the figure and data to answer the question.
    - If HEPData bin data is available, prioritize it for numeric claims.
    - Extract specific claims (numeric or qualitative) supporting the answer.
    
    OUTPUT FORMAT (JSON):
    {{
        "answer": "Natural language answer...",
        "claims": [
            {{
                "statement": "The exclusion limit at 1500 GeV is 0.05 pb",
                "is_numeric": true,
                "is_limit": true,
                "evidence_content": "HEPData bin x=1500 y=0.05",
                "confidence": 0.95
            }}
        ]
    }}
    
    Return ONLY valid JSON.
    """

        try:
            from utils.llm_json import ollama_generate_json
            response = ollama_generate_json(prompt, model='llama3.2', temperature=0.2)
            
            answer = response.get('answer', '')
            claims = response.get('claims', [])
            
            if include_bin_data:
                if has_bins:
                    answer = answer + "\n\nHEPData: bin-level data was available and used to verify numeric statements."
                elif vision_text:
                    answer = answer + "\n\nHEPData: no bin-level data available for this figure; any numbers inferred from the image are unverified."
            
            # Enrich claims with figure_id
            for claim in claims:
                claim['figure_id'] = figure.get('figure_id')
                
            return {
                "answer": answer,
                "claims": claims,
                "figure_id": figure.get('figure_id')
            }
        except Exception as e:
            logger.error(f"Figure question answering failed: {e}")
            return {
                "answer": "I apologize, but I'm unable to analyze that figure at the moment (error).",
                "claims": []
            }


graph_agent = None


def get_graph_agent() -> "GraphAgent":
    """Return a lazily-initialized singleton GraphAgent."""
    global graph_agent
    if graph_agent is None:
        graph_agent = GraphAgent()
    return graph_agent


# ═══════════════════════════════════════════════════════════════════
# MULTI-PAPER COMPARISON FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def create_multi_paper_comparison(
    figure_ids: List[int],
    title: str = "Cross-Paper Limit Comparison",
    show_bands: bool = True,
) -> Dict[str, Any]:
    """
    Create a comparison plot from multiple figures across papers.
    
    Args:
        figure_ids: List of figure IDs to compare
        title: Plot title
        show_bands: Whether to show uncertainty bands
        
    Returns:
        Dictionary with plot_path and comparison metadata
    """
    from utils.multi_paper_plot import (
        MultiPaperPlotter, 
        extract_limit_data_from_figure,
    )
    
    agent = get_graph_agent()
    plotter = MultiPaperPlotter()
    
    paper_data = []
    for fig_id in figure_ids:
        data = extract_limit_data_from_figure(agent.db, fig_id)
        if data:
            paper_data.append(data)
        else:
            logger.warning(f"Could not extract data from figure {fig_id}")
    
    if len(paper_data) < 2:
        return {
            "success": False,
            "error": f"Need at least 2 figures for comparison, got {len(paper_data)}",
            "plot_path": None,
        }
    
    result = plotter.plot_limit_comparison(paper_data, title=title, show_bands=show_bands)
    
    return {
        "success": True,
        "plot_path": result.plot_path,
        "papers_included": result.papers_included,
        "x_overlap_range": result.x_overlap_range,
        "comparison_notes": result.comparison_notes,
        "warnings": result.warnings,
    }


def check_cross_paper_consistency(
    figure_ids: List[int],
    x_point: float,
) -> Dict[str, Any]:
    """
    Check consistency of limits at a specific x-point across papers.
    
    Args:
        figure_ids: List of figure IDs to compare
        x_point: The x value to compare at
        
    Returns:
        Dictionary with consistency assessment
    """
    from utils.multi_paper_plot import (
        MultiPaperPlotter,
        extract_limit_data_from_figure,
    )
    
    agent = get_graph_agent()
    plotter = MultiPaperPlotter()
    
    paper_data = []
    for fig_id in figure_ids:
        data = extract_limit_data_from_figure(agent.db, fig_id)
        if data:
            paper_data.append(data)
    
    if len(paper_data) < 2:
        return {
            "success": False,
            "error": f"Need at least 2 figures for comparison, got {len(paper_data)}",
        }
    
    result = plotter.plot_consistency_check(paper_data, x_point=x_point)
    result["success"] = True
    return result


if not os.getenv("HEP_COPILOT_DISABLE_SINGLETONS"):
    try:
        graph_agent = GraphAgent()
    except Exception as e:
        logger.warning(f"GraphAgent singleton init skipped: {e}")
        graph_agent = None


# Convenience function
def search_hep_figures(question: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Search for HEP figures (convenience function)"""
    return get_graph_agent().search_figures(question, top_k)
