"""CLI: ingest ONE paper from a downloaded HEPData CSV pack + arXiv TeX source.

This is the simplest reproducible workflow for your thesis:
1) reset/init DB
2) ingest paper text (TeX) into papers/sections/equations/figures(titles only)
3) ingest HEPData CSV pack into hep_tables/table_rows + hep_figures/hep_bins

Example:
  python -m scripts.ingest_local_hepdata_pack \
    --tex /path/to/arXiv-2410.09164v2/EXO-18-002_temp.tex \
    --csv-pack /path/to/HEPData-ins2840007-v1-csv \
    --record ins2840007 --version 1

You can run this 3 times (for 3 papers), or extend it later to batch ingest.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from data_processing.latex_parser import LaTeXParser
from data_sources.hepdata_csv_ingest import ingest_hepdata_csv_pack
from database.db_manager import DatabaseManager
from utils.logger import logger


def _guess_arxiv_id_from_path(p: Path) -> str:
    # Typical: .../arXiv-2410.09164v2/...
    m = re.search(r"arXiv-(\d{4}\.\d{4,5}v\d+)", str(p))
    if m:
        return m.group(1)
    # Fallback: try to find 4digits.5digits
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", str(p))
    if m:
        return (m.group(1) + (m.group(2) or "")).strip()
    return p.stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True, help="Path to main .tex file")
    ap.add_argument("--csv-pack", required=True, help="Directory with CSV files (HEPData ...-csv)")
    ap.add_argument("--record", default=None, help="HEPData record id (e.g. ins2840007)")
    ap.add_argument("--version", type=int, default=1, help="HEPData version (default 1)")
    ap.add_argument("--paper-arxiv", default=None, help="Override arXiv id")
    ap.add_argument("--authors", default="", help="Optional authors string")
    args = ap.parse_args()

    tex_path = Path(args.tex).expanduser().resolve()
    csv_pack = Path(args.csv_pack).expanduser().resolve()

    if not tex_path.exists():
        raise SystemExit(f"TeX not found: {tex_path}")
    if not csv_pack.exists() or not csv_pack.is_dir():
        raise SystemExit(f"CSV pack dir not found: {csv_pack}")

    parser = LaTeXParser()
    paper_data = parser.parse_file(str(tex_path))

    db = DatabaseManager()
    arxiv_id = (args.paper_arxiv or _guess_arxiv_id_from_path(tex_path)).strip()

    paper_id = db.insert_paper(
        {
            "arxiv_id": arxiv_id,
            "title": paper_data.get("title") or arxiv_id,
            "abstract": paper_data.get("abstract") or "",
            "authors": args.authors or "",
            "pdf_url": None,
            "hepdata_record_id": args.record,
            "hepdata_version": int(args.version or 1),
            "embedding": None,
        }
    )

    # Sections
    sections = []
    for i, sec in enumerate(paper_data.get("sections") or []):
        sections.append(
            {
                "paper_id": paper_id,
                "title": sec.get("title") or "",
                "content": sec.get("content") or "",
                "section_number": str(i + 1),
                "level": int(sec.get("level") or 1),
                "embedding": None,
            }
        )
    if sections:
        db.bulk_insert_sections(sections)

    # Equations
    eqs = []
    for eq in paper_data.get("equations") or []:
        eqs.append(
            {
                "paper_id": paper_id,
                "latex": eq.get("latex") or "",
                "label": eq.get("label"),
                "context": eq.get("context") or "",
                "embedding": None,
            }
        )
    if eqs:
        db.bulk_insert_equations(eqs)

    logger.info(f"Inserted paper_id={paper_id} arxiv_id={arxiv_id}")

    # HEPData CSV pack
    res = ingest_hepdata_csv_pack(
        pack_dir=csv_pack,
        paper_id=paper_id,
        record_id=args.record,
        version=int(args.version or 1),
        db=db,
    )

    # Final stats
    out = {
        "paper_id": paper_id,
        "arxiv_id": arxiv_id,
        "title": paper_data.get("title") or "",
        "sections": len(sections),
        "equations": len(eqs),
        **res,
    }
    print(out)


if __name__ == "__main__":
    main()
