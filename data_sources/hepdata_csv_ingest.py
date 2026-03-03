"""Local HEPData CSV ingestion.

Ingests a downloaded HEPData CSV export ("HEPData-insXXXXXXX-vN-csv.zip" or an
already-unzipped directory) into the project's PostgreSQL schema.

Why this module:
- Your thesis workflow is: pick 3 papers, download their HEPData CSV packs,
  keep everything offline and reproducible.
- The original codebase also supports *online* ingestion via the HEPData JSON
  API. This file adds a deterministic offline path.

What gets ingested:
- Table*.csv  -> hep_tables + table_rows
- Everything else ending with .csv -> hep_figures + hep_bins

Notes about the HEPData CSV format:
- Files start with metadata lines prefixed by "#:".
- A figure CSV can contain multiple "blocks" (multiple dependent variables):
  blocks are separated by blank lines, and each block repeats a header row.
- We store all blocks under a *single* hep_figures row (one per CSV file).
  Each bin row stores its block name in bin_data['series'].
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from database.db_manager import DatabaseManager
from utils.logger import logger


_META_PREFIX = "#:"


@dataclass(frozen=True)
class CSVBlock:
    """A single block inside a HEPData CSV file."""

    header: List[str]
    rows: List[List[str]]


def _to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _read_metadata_and_lines(csv_path: Path) -> Tuple[Dict[str, str], List[str]]:
    meta: Dict[str, str] = {}
    lines: List[str] = []
    for raw in csv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith(_META_PREFIX):
            # Example: "#: description: ..."
            m = re.match(r"^#:\s*([^:]+):\s*(.*)$", raw)
            if m:
                k = m.group(1).strip().lower()
                v = m.group(2).strip()
                meta[k] = v
            continue
        lines.append(raw)
    return meta, lines


def _split_into_blocks(lines: List[str]) -> List[CSVBlock]:
    """Split body lines into blocks separated by blank lines.

    Each block starts with a header row.
    """
    blocks: List[CSVBlock] = []
    buf: List[str] = []
    for ln in lines:
        if ln.strip() == "":
            if buf:
                blocks.append(_parse_block(buf))
                buf = []
            continue
        buf.append(ln)
    if buf:
        blocks.append(_parse_block(buf))
    # Drop empty blocks
    blocks = [b for b in blocks if b.header and b.rows]
    return blocks


def _parse_block(lines: List[str]) -> CSVBlock:
    reader = csv.reader(lines)
    rows = list(reader)
    if not rows:
        return CSVBlock(header=[], rows=[])
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if any(str(x).strip() for x in r)]
    return CSVBlock(header=header, rows=data)


def _infer_x_mapping(header: List[str]) -> Tuple[int, Optional[int], Optional[int]]:
    """Infer indices for x_mid, x_low, x_high.

    Many HEPData CSVs look like:
      X, X LOW, X HIGH, Y

    We assume the first column is x_mid. If the header contains 'LOW'/'HIGH'
    in columns 2/3 we treat them as x_low/x_high.
    """
    if len(header) >= 3 and "low" in header[1].lower() and "high" in header[2].lower():
        return 0, 1, 2
    if len(header) >= 4 and "low" in header[1].lower() and "high" in header[2].lower():
        return 0, 1, 2
    return 0, None, None


def _guess_table_number(name: str) -> Optional[str]:
    m = re.search(r"table\s*(\d+)", name, flags=re.IGNORECASE)
    return m.group(1) if m else None


def _guess_figure_number(name: str) -> Optional[str]:
    m = re.search(r"figure\s*(\d+)", name, flags=re.IGNORECASE)
    return m.group(1) if m else None


def ingest_hepdata_csv_pack(
    *,
    pack_dir: str | Path,
    paper_id: int,
    record_id: Optional[str] = None,
    version: Optional[int] = None,
    db: Optional[DatabaseManager] = None,
    limit_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Ingest an unzipped HEPData CSV directory into DB.

    Args:
        pack_dir: directory containing many .csv files (e.g. ".../HEPData-ins....-csv/")
        paper_id: target paper_id in DB
        record_id/version: stored in hep_figures.metadata for provenance (optional)
        limit_files: for debugging
    """
    pack = Path(pack_dir)
    if not pack.exists() or not pack.is_dir():
        raise FileNotFoundError(f"HEPData CSV pack dir not found: {pack}")

    dbm = db or DatabaseManager()

    csv_files = sorted([p for p in pack.glob("*.csv") if p.is_file() and not p.name.startswith("._")])
    if limit_files is not None:
        csv_files = csv_files[: int(limit_files)]

    inserted_tables = 0
    inserted_table_rows = 0
    inserted_figures = 0
    inserted_bins = 0
    errors: List[str] = []

    for fp in csv_files:
        try:
            meta, body_lines = _read_metadata_and_lines(fp)
            name = meta.get("name") or fp.stem
            desc = meta.get("description") or ""
            table_doi = meta.get("table_doi") or ""

            # Heuristic: Table*.csv are (mostly) 2-column textual/numeric tables.
            if fp.name.lower().startswith("table"):
                blocks = _split_into_blocks(body_lines)
                # Most tables are single block.
                block = blocks[0] if blocks else None
                if not block:
                    continue

                headers = block.header
                rows = block.rows

                table_id = dbm.insert_table(
                    {
                        "paper_id": paper_id,
                        "table_number": _guess_table_number(name) or name,
                        "caption": desc or name,
                        "label": None,
                        "context": "",
                        "header": headers,
                        "embedding": None,
                    }
                )

                # Convert each row into a small dict using headers if possible.
                row_dicts: List[Dict[str, Any]] = []
                for r in rows:
                    if headers and len(r) == len(headers):
                        d = {headers[i]: r[i] for i in range(len(headers))}
                    else:
                        d = {f"col{i}": r[i] for i in range(len(r))}
                    if table_doi:
                        d["table_doi"] = table_doi
                    row_dicts.append(d)

                dbm.insert_table_rows(table_id, row_dicts)
                inserted_tables += 1
                inserted_table_rows += len(row_dicts)
                continue

            # Everything else: treat as "figure-like" numeric data.
            blocks = _split_into_blocks(body_lines)
            if not blocks:
                continue

            # File-level observable and series list
            observable = blocks[0].header[0] if blocks[0].header else ""
            y_vars: List[str] = []
            for b in blocks:
                if b.header:
                    y_vars.append(b.header[-1])

            figure_id = dbm.insert_figure(
                {
                    "paper_id": paper_id,
                    "figure_number": _guess_figure_number(name),
                    "caption": desc or name,
                    "label": None,
                    "graphics_path": None,
                    "observable": observable,
                    "y_variables": y_vars,
                    "qualifiers": {"csv_name": name},
                    "metadata": {
                        "source": "hepdata_csv",
                        "record_id": record_id,
                        "version": version,
                        "table_doi": table_doi,
                        "file": fp.name,
                        "name": name,
                    },
                    "section_summary": None,
                    "embedding": None,
                }
            )
            inserted_figures += 1

            # Insert bins for all blocks
            bins: List[Dict[str, Any]] = []
            for b in blocks:
                x_mid_idx, x_low_idx, x_high_idx = _infer_x_mapping(b.header)
                series_name = b.header[-1] if b.header else "series"
                # y is usually last column
                y_idx = len(b.header) - 1 if b.header else -1

                for i, r in enumerate(b.rows):
                    if not r or y_idx >= len(r) or x_mid_idx >= len(r):
                        continue

                    x_mid = _to_float(r[x_mid_idx])
                    x_low = _to_float(r[x_low_idx]) if x_low_idx is not None and x_low_idx < len(r) else None
                    x_high = _to_float(r[x_high_idx]) if x_high_idx is not None and x_high_idx < len(r) else None
                    y_val = _to_float(r[y_idx])

                    # No explicit uncertainties in these CSVs; keep y_error None.
                    bins.append(
                        {
                            "x_low": x_low,
                            "x_high": x_high,
                            "x_mid": x_mid,
                            "y_value": y_val,
                            "y_error": None,
                            "bin_data": {
                                "series": series_name,
                                "row": i,
                                "header": b.header,
                                "raw": r,
                            },
                        }
                    )

            dbm.bulk_insert_bins(figure_id, bins)
            inserted_bins += len(bins)

        except Exception as e:
            msg = f"Failed to ingest CSV '{fp.name}': {e}"
            logger.error(msg)
            errors.append(msg)

    return {
        "paper_id": paper_id,
        "files_found": len(csv_files),
        "tables_inserted": inserted_tables,
        "table_rows_inserted": inserted_table_rows,
        "figures_inserted": inserted_figures,
        "bins_inserted": inserted_bins,
        "errors": errors,
    }
