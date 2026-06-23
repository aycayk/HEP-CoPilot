"""Small HEPData CSV helpers used by tests and ingestion scripts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def read_hepdata_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a simple HEPData-style CSV file into dictionaries.

    This helper intentionally avoids database access. Full ingestion into
    PostgreSQL is handled by the existing HEPData ingestion modules.
    """

    csv_path = Path(path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(row for row in handle if row.strip() and not row.startswith("#"))
        return [dict(row) for row in reader]


def coerce_float(value: Any) -> float | None:
    """Convert a CSV value to float when possible."""

    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
