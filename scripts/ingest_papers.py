"""Document the publication-ingestion entry point for HEP-CoPilot.

The public repository does not commit full arXiv source dumps. Download the
publication source package from arXiv locally, then pass its TeX file to the
database ingestion workflow used by the manuscript.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a local publication TeX source path.")
    parser.add_argument("tex_path", type=Path, help="Path to a locally downloaded arXiv TeX source file.")
    args = parser.parse_args()

    if not args.tex_path.exists():
        raise SystemExit(f"TeX source not found: {args.tex_path}")

    print(f"Publication source available: {args.tex_path}")
    print("Use data_processing.latex_parser and database/init_db.py for full local ingestion.")


if __name__ == "__main__":
    main()
