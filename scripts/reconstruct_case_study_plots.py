"""Reconstruct simple case-study curves from local HEPData CSV files.

This script is intentionally conservative: it validates that the case-study
CSV folders exist and reports candidate CSV files. Full manuscript figures can
be reconstructed by passing structured records through `agents.PlotterAgent`
or the project plotting utilities after local database ingestion.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_DATA_ROOT = Path("data/hepdata")


def main() -> None:
    parser = argparse.ArgumentParser(description="List local HEPData CSV inputs for plot reconstruction.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    for case_dir in sorted(args.data_root.glob("paper*")):
        csv_files = sorted(case_dir.rglob("*.csv"))
        print(f"{case_dir}: {len(csv_files)} CSV files")
        for csv_file in csv_files[:5]:
            print(f"  {csv_file}")


if __name__ == "__main__":
    main()
