"""CLI: ingest a local LaTeX paper into PostgreSQL (papers + sections).

Example:
  conda run -n hep_copilot python -m scripts.ingest_tex_paper \
    --tex /Users/ayca.yerlikaya/Downloads/phase_3/MAIN/data/SUS-23-008.tex \
    --arxiv-id SUS-23-008 \
    --max-sections 40

Notes:
- Uses config/.env database settings.
- Requires pgvector extension + schema.sql already applied.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from data_processing.latex_parser import LaTeXParser
from database.db_manager import DatabaseManager
from utils.logger import logger


def _section_text_for_embedding(section: Dict[str, Any], *, max_chars: int = 1800) -> str:
    title = (section.get("title") or "").strip()
    content = (section.get("content") or "").strip()
    text = f"{title}\n\n{content}".strip()
    return text[:max_chars]


def ingest_tex_paper(
    *,
    tex_path: str,
    arxiv_id: Optional[str] = None,
    authors: str = "CMS Collaboration",
    pdf_url: Optional[str] = None,
    max_sections: Optional[int] = None,
    no_embeddings: bool = False,
    hepdata_record_id: Optional[str] = None,
    hepdata_version: Optional[int] = None,
) -> Dict[str, Any]:
    path = Path(tex_path)
    if not path.exists():
        raise FileNotFoundError(f"TeX file not found: {path}")

    paper_key = (arxiv_id or path.stem).strip()
    if not paper_key:
        raise ValueError("arxiv_id is required (non-empty)")

    parser = LaTeXParser()
    parsed = parser.parse_file(str(path))
    raw_text = parsed.get('raw_text') or ''

    title = (parsed.get("title") or "").strip() or paper_key
    abstract = (parsed.get("abstract") or "").strip()

    # Best-effort: if a sibling PDF exists, store its path.
    if pdf_url is None:
        sibling_pdf = path.with_suffix(".pdf")
        if sibling_pdf.exists():
            pdf_url = str(sibling_pdf)

    embed = None
    if not no_embeddings:
        try:
            from utils.embeddings import get_embedding_model
            embed = get_embedding_model()
        except Exception as e:
            logger.warning(f"Embeddings disabled (model unavailable): {e}")
            embed = None

    paper_embedding = None
    if embed is not None:
        if abstract:
            paper_embedding = embed.embed(abstract)
        elif title:
            paper_embedding = embed.embed(title)

    db = DatabaseManager()

    paper_id: int
    try:
        paper_id = db.insert_paper(
            {
                "arxiv_id": paper_key,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "pdf_url": pdf_url,
                "embedding": paper_embedding,
                "hepdata_record_id": hepdata_record_id,
                "hepdata_version": hepdata_version,
            }
        )
    except Exception as e:
        # If the paper already exists, reuse it (do not duplicate sections/tables by default)
        existing = db.get_paper_by_arxiv_id(paper_key)
        if not existing:
            raise
        paper_id = int(existing.get("paper_id"))
        logger.warning(f"Paper already exists (arxiv_id={paper_key}); reusing paper_id={paper_id}. Error was: {e}")

    sections: List[Dict[str, Any]] = list(parsed.get("sections") or [])
    if max_sections is not None:
        sections = sections[: max_sections]

    section_rows: List[Dict[str, Any]] = []
    if db.count_sections(paper_id) == 0:
        for idx, s in enumerate(sections, start=1):
            sec_title = (s.get("title") or "").strip() or f"Section {idx}"
            sec_content = (s.get("content") or "").strip()
            if not sec_content:
                continue

            sec_vec = embed.embed(_section_text_for_embedding(s)) if embed is not None else None
            section_rows.append(
                {
                    "paper_id": paper_id,
                    "title": sec_title,
                    "content": sec_content,
                    "section_number": str(idx),
                    "level": int(s.get("level") or 1),
                    **({"embedding": sec_vec} if sec_vec is not None else {}),
                }
            )

        if section_rows:
            db.bulk_insert_sections(section_rows)
    else:
        logger.info(f"Skipping sections insert: paper_id={paper_id} already has sections")

    # Tables
    parsed_tables: List[Dict[str, Any]] = list(parsed.get("tables") or [])
    inserted_tables = 0
    inserted_table_rows = 0
    if db.count_tables(paper_id) == 0:
        for t_idx, t in enumerate(parsed_tables, start=1):
            rows = list(t.get("rows") or [])
            if not rows:
                continue

            header = [str(c).strip() for c in (rows[0] or [])]
            body = rows[1:] if len(rows) > 1 else []
            if not any(h for h in header):
                header = [f"col_{i+1}" for i in range(max((len(r) for r in rows), default=0))]

            table_text_for_embedding = "\n".join(
                [
                    (t.get("caption") or "").strip(),
                    (t.get("label") or "").strip(),
                    " | ".join(header),
                ]
            ).strip()
            table_embedding = embed.embed(table_text_for_embedding) if (embed is not None and table_text_for_embedding) else None

            table_id = db.insert_table(
                {
                    "paper_id": paper_id,
                    "table_number": str(t_idx),
                    "caption": (t.get("caption") or "").strip(),
                    "label": (t.get("label") or "").strip(),
                    "context": (t.get("raw_latex") or "").strip()[:4000],
                    "header": header,
                    **({"embedding": table_embedding} if table_embedding is not None else {}),
                }
            )

            row_dicts: List[Dict[str, Any]] = []
            for r in body:
                r = list(r or [])
                row_obj: Dict[str, Any] = {}
                for c_idx, col_name in enumerate(header):
                    key = col_name if col_name else f"col_{c_idx+1}"
                    row_obj[key] = str(r[c_idx]).strip() if c_idx < len(r) else ""
                row_dicts.append(row_obj)

            if row_dicts:
                db.insert_table_rows(table_id, row_dicts)

            inserted_tables += 1
            inserted_table_rows += len(row_dicts)
    else:
        logger.info(f"Skipping tables insert: paper_id={paper_id} already has tables")

    # Figures (TeX-derived)
    inserted_figures = 0
    parsed_figures: List[Dict[str, Any]] = list(parsed.get('figures') or [])
    if db.count_figures(paper_id, source='tex') == 0:
        try:
            from utils.latex_utils import LaTeXCleaner

            cleaner = LaTeXCleaner()
        except Exception:
            cleaner = None

        def _parse_figure_number(caption: str, label: str, raw_latex: str) -> Optional[str]:
            import re

            for text in [caption or '', label or '', raw_latex or '']:
                m = re.search(r"\bfig(?:ure)?\s*\.?\s*(\d{1,3})\b", text, flags=re.IGNORECASE)
                if m:
                    return m.group(1)
                m = re.search(r"\bfig:(\d{1,3})\b", text, flags=re.IGNORECASE)
                if m:
                    return m.group(1)
            return None

        def _resolve_graphics_path(tex_dir: Path, gpath: str) -> str:
            gpath = (gpath or '').strip()
            if not gpath:
                return ''

            candidate = Path(gpath)
            if not candidate.is_absolute():
                candidate = (tex_dir / candidate)

            # If has suffix and exists
            if candidate.suffix and candidate.exists():
                return str(candidate)

            # Try common extensions
            for ext in ['.pdf', '.png', '.jpg', '.jpeg']:
                cand2 = candidate.with_suffix(ext)
                if cand2.exists():
                    return str(cand2)

            # Fallback: search by basename under the project folder (best-effort)
            base = candidate.name
            stems = [candidate.stem]
            for ext in ['.pdf', '.png', '.jpg', '.jpeg']:
                targets = {base, candidate.stem + ext}
                try:
                    for root, _, files in os.walk(str(tex_dir)):
                        for fn in files:
                            if fn in targets:
                                return str(Path(root) / fn)
                except Exception:
                    pass

            # As-is (best-effort)
            return str(candidate)

        tex_dir = path.parent
        for f_idx, f in enumerate(parsed_figures, start=1):
            caption = (f.get('caption') or '').strip()
            label = (f.get('label') or '').strip()
            graphics_path = _resolve_graphics_path(tex_dir, f.get('graphics_path') or '')
            raw_latex = f.get('raw_latex') or ''

            if not (caption or label or graphics_path):
                continue

            figure_number = _parse_figure_number(caption, label, raw_latex) or str(f_idx)

            # Context around the figure environment (best-effort)
            section_summary = caption
            if raw_text and raw_latex:
                pos = raw_text.find(raw_latex)
                if pos != -1:
                    snippet = raw_text[max(0, pos - 800) : min(len(raw_text), pos + len(raw_latex) + 800)]
                    if cleaner is not None:
                        section_summary = cleaner.clean(snippet)[:2000]
                    else:
                        section_summary = snippet[:2000]

            fig_embed = None
            if embed is not None:
                text_for_embed = "\n".join([caption, label, section_summary]).strip()
                if text_for_embed:
                    fig_embed = embed.embed(text_for_embed[:1800])

            db.insert_figure(
                {
                    'paper_id': paper_id,
                    'figure_number': str(figure_number),
                    'caption': caption,
                    'label': label,
                    'graphics_path': graphics_path,
                    'observable': '',
                    'y_variables': [],
                    'qualifiers': {},
                    'metadata': {
                        'source': 'tex',
                        'tex_graphics_path': (f.get('graphics_path') or '').strip(),
                    },
                    'section_summary': section_summary,
                    **({'embedding': fig_embed} if fig_embed is not None else {}),
                }
            )
            inserted_figures += 1
    else:
        logger.info(f"Skipping TeX figure insert: paper_id={paper_id} already has tex figures")

    result = {
        "paper_id": paper_id,
        "arxiv_id": paper_key,
        "title": title,
        "inserted_sections": len(section_rows),
        "total_parsed_sections": len(parsed.get("sections") or []),
        "inserted_tables": inserted_tables,
        "inserted_table_rows": inserted_table_rows,
        "inserted_figures": inserted_figures,
        "embeddings": bool(embed is not None),
    }
    logger.info(f"✅ TeX ingest complete: {result}")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tex", required=True, help="Path to a .tex file")
    p.add_argument("--arxiv-id", default=None, help="papers.arxiv_id (defaults to file stem)")
    p.add_argument("--authors", default="CMS Collaboration")
    p.add_argument("--pdf-url", default=None, help="Optional PDF url/path")
    p.add_argument("--max-sections", type=int, default=40)
    p.add_argument("--no-embeddings", action="store_true", help="Insert text only; skip embedding generation")
    p.add_argument("--hepdata-record-id", default=None, help="Optional HEPData record id (e.g., ins1866118)")
    p.add_argument("--hepdata-version", type=int, default=None, help="Optional HEPData record version (e.g., 1)")
    args = p.parse_args()

    ingest_tex_paper(
        tex_path=args.tex,
        arxiv_id=args.arxiv_id,
        authors=args.authors,
        pdf_url=args.pdf_url,
        max_sections=args.max_sections,
        no_embeddings=args.no_embeddings,
        hepdata_record_id=args.hepdata_record_id,
        hepdata_version=args.hepdata_version,
    )


if __name__ == "__main__":
    main()
