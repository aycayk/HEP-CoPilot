"""Validate local HEPData CSV folders for the manuscript case studies."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_DATA_ROOT = Path("data/hepdata")


def count_csv_files(path: Path) -> int:
    """Count CSV files under a HEPData case-study folder."""

    return sum(1 for _ in path.rglob("*.csv"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local HEPData CSV folders.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    expected = {
        "paper1_hscp": "INS2840007",
        "paper2_displaced_llp": "INS2829524",
        "paper3_top_squark": "INS2933169",
    }

    for folder, record in expected.items():
        path = args.data_root / folder
        if not path.exists():
            raise SystemExit(f"Missing {record} folder: {path}")
        print(f"{record}: {count_csv_files(path)} CSV files in {path}")


if __name__ == "__main__":
    main()
