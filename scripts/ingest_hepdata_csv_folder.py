"""CLI: ingest a local HEPData CSV export folder into hep_figures + hep_bins.

This supports the common HEPData "CSV export" format where files contain:
- metadata lines starting with "#:"
- a header row
- numeric data rows

Example:
  conda run -n hep_copilot python -m scripts.ingest_hepdata_csv_folder \
    --csv-dir /Users/.../HEPData-ins1866118-v1-csv \
    --paper-id 1 \
    --record ins1866118 \
    --version 1

Notes:
- Respects HEP_COPILOT_DISABLE_EMBEDDINGS=1 (stores NULL embeddings).
- Each TableN.csv becomes one hep_figures row (metadata.source='hepdata').
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from database.db_manager import DatabaseManager
from utils.logger import logger


_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")


def _to_float(v: str) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().strip('"')
    if not s:
        return None
    if not _NUM_RE.match(s):
        return None
    try:
        return float(s)
    except Exception:
        return None


@dataclass
class ParsedCSV:
    metadata: Dict[str, str]
    headers: List[str]
    rows: List[List[str]]


def _parse_hepdata_csv(path: Path) -> ParsedCSV:
    metadata: Dict[str, str] = {}
    headers: List[str] = []
    rows: List[List[str]] = []

    # Read raw lines first to peel off metadata.
    raw_lines = path.read_text(errors="replace").splitlines()

    data_lines: List[str] = []
    for line in raw_lines:
        line = line.rstrip("\n").rstrip("\r")
        if line.startswith("#:"):
            # format: "#: key: value" or "#: key: value  #: key2: value2"
            # We'll split on "#:" and parse each segment.
            segs = [s.strip() for s in line.split("#:") if s.strip()]
            for seg in segs:
                if ":" in seg:
                    k, v = seg.split(":", 1)
                    metadata[k.strip()] = v.strip()
            continue
        if line.startswith("#"):
            continue
        if not line.strip():
            continue
        data_lines.append(line)

    if not data_lines:
        return ParsedCSV(metadata=metadata, headers=[], rows=[])

    reader = csv.reader(data_lines)
    try:
        headers = [h.strip() for h in next(reader)]
    except StopIteration:
        return ParsedCSV(metadata=metadata, headers=[], rows=[])

    for r in reader:
        if not r:
            continue
        rows.append([c.strip() for c in r])

    return ParsedCSV(metadata=metadata, headers=headers, rows=rows)


def _infer_columns(headers: List[str], rows: List[List[str]]) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]:
    """Infer x_mid, x_low, x_high, y, y_err (single) column indices.

    Returns indices; any may be None.
    """
    if not headers or not rows:
        return None, None, None, None, None

    # Look for explicit LOW/HIGH columns.
    low_idx = None
    high_idx = None
    mid_idx = None

    for i, h in enumerate(headers):
        hh = h.upper()
        if " LOW" in hh or hh.endswith(" LOW") or "LOW" == hh:
            low_idx = i
        if " HIGH" in hh or hh.endswith(" HIGH") or "HIGH" == hh:
            high_idx = i

    # Mid is often the same variable without LOW/HIGH.
    if low_idx is not None:
        base = re.sub(r"\s*\[.*?\]", "", headers[low_idx], flags=re.IGNORECASE)
        base = base.replace("LOW", "").strip().lower()
        for i, h in enumerate(headers):
            if i in (low_idx, high_idx):
                continue
            if base and base in h.lower() and ("low" not in h.lower()) and ("high" not in h.lower()):
                mid_idx = i
                break

    # Find numeric columns (using first few rows)
    numeric_cols: List[int] = []
    sample_n = min(5, len(rows))
    for i in range(len(headers)):
        ok = 0
        for j in range(sample_n):
            if i >= len(rows[j]):
                continue
            if _to_float(rows[j][i]) is not None:
                ok += 1
        if ok >= max(1, sample_n // 2):
            numeric_cols.append(i)

    # Choose y: first numeric column that is not x columns.
    candidate_y = None
    for i in numeric_cols:
        if i not in {mid_idx, low_idx, high_idx}:
            # skip obvious error columns
            if "error" in headers[i].lower() or "unc" in headers[i].lower():
                continue
            candidate_y = i
            break

    # Choose x_mid if still None: first numeric col
    if mid_idx is None:
        for i in numeric_cols:
            if i not in {candidate_y}:
                mid_idx = i
                break

    # y_err: prefer columns containing 'error'/'unc' and same sign sym
    yerr_idx = None
    for i, h in enumerate(headers):
        if i == candidate_y:
            continue
        if "error" in h.lower() or "unc" in h.lower():
            yerr_idx = i
            break

    return mid_idx, low_idx, high_idx, candidate_y, yerr_idx


def ingest_csv_dir(
    *,
    csv_dir: str,
    paper_id: int,
    record_id: Optional[str] = None,
    version: int = 1,
    max_tables: Optional[int] = None,
) -> Dict[str, Any]:
    base = Path(csv_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"CSV dir not found: {base}")

    # Default record_id from folder name like HEPData-ins1866118-v1-csv
    if not record_id:
        m = re.search(r"ins\d+", base.name)
        record_id = m.group(0) if m else ""

    embed = None
    if os.getenv("HEP_COPILOT_DISABLE_EMBEDDINGS", "0") != "1":
        try:
            from utils.embeddings import get_embedding_model

            embed = get_embedding_model()
        except Exception as e:
            logger.warning(f"Embeddings unavailable; ingesting CSV without embeddings: {e}")

    db = DatabaseManager()

    files = sorted(base.glob("Table*.csv"), key=lambda p: int(re.search(r"\d+", p.stem).group(0)) if re.search(r"\d+", p.stem) else 10**9)
    if max_tables is not None:
        files = files[:max_tables]

    inserted_figures = 0
    inserted_bins = 0
    errors: List[str] = []

    for f in files:
        try:
            parsed = _parse_hepdata_csv(f)
            if not parsed.headers or not parsed.rows:
                continue

            table_no = None
            m = re.search(r"(\d+)", f.stem)
            if m:
                table_no = int(m.group(1))

            # Caption preference: HEPData description line
            caption = parsed.metadata.get("description") or parsed.metadata.get("name") or f.stem
            observable = ""

            x_mid_i, x_low_i, x_high_i, y_i, yerr_i = _infer_columns(parsed.headers, parsed.rows)
            if x_mid_i is not None and y_i is not None:
                observable = f"{parsed.headers[y_i]} vs {parsed.headers[x_mid_i]}"

            figure_text = "\n".join(
                [
                    f"HEPData CSV table: {parsed.metadata.get('name', f.stem)}",
                    f"Description: {caption}",
                    f"Observable: {observable}",
                    f"Record: {record_id}",
                    "Columns: " + ", ".join(parsed.headers[:12]),
                ]
            ).strip()
            fig_emb = embed.embed(figure_text) if (embed is not None and figure_text) else None

            figure_id = db.insert_figure(
                {
                    "paper_id": paper_id,
                    "figure_number": None,
                    "caption": caption,
                    "label": None,
                    "graphics_path": None,
                    "observable": observable,
                    "y_variables": [parsed.headers[y_i]] if (y_i is not None) else [],
                    "qualifiers": {},
                    "metadata": {
                        "source": "hepdata",
                        "record_id": record_id,
                        "version": version,
                        "table_csv": f.name,
                        "table_number": table_no,
                        "hepdata_meta": parsed.metadata,
                        "columns": parsed.headers,
                        "mapping_note": "CSV ingest: semantic match at answer-time; no fixed Figure↔Table mapping.",
                    },
                    **({"embedding": fig_emb} if fig_emb is not None else {}),
                }
            )
            inserted_figures += 1

            bins: List[Dict[str, Any]] = []
            for idx, row in enumerate(parsed.rows):
                # Guard short rows
                if y_i is None or x_mid_i is None:
                    continue
                if max(x_mid_i, y_i) >= len(row):
                    continue

                x_mid = _to_float(row[x_mid_i])
                x_low = _to_float(row[x_low_i]) if (x_low_i is not None and x_low_i < len(row)) else None
                x_high = _to_float(row[x_high_i]) if (x_high_i is not None and x_high_i < len(row)) else None
                y_val = _to_float(row[y_i])

                # If x_mid is missing but low/high exist, infer mid
                if x_mid is None and (x_low is not None and x_high is not None):
                    x_mid = 0.5 * (x_low + x_high)

                # y error: if CSV has error+ and error-, store max(|+|,|-|)
                y_err = None
                if yerr_i is not None and yerr_i < len(row):
                    y_err = _to_float(row[yerr_i])
                else:
                    # Look for error +/-
                    err_p = None
                    err_m = None
                    for i, h in enumerate(parsed.headers):
                        hl = h.lower()
                        if "error" in hl and "+" in hl and i < len(row):
                            err_p = _to_float(row[i])
                        if "error" in hl and "-" in hl and i < len(row):
                            err_m = _to_float(row[i])
                    if err_p is not None or err_m is not None:
                        y_err = max(abs(err_p or 0.0), abs(err_m or 0.0))

                # Build bin_data with full row keyed by header
                row_obj: Dict[str, Any] = {}
                for i, h in enumerate(parsed.headers):
                    if i < len(row):
                        row_obj[h] = row[i]

                bins.append(
                    {
                        "x_low": x_low,
                        "x_high": x_high,
                        "x_mid": x_mid,
                        "y_value": y_val,
                        "y_error": y_err,
                        "bin_data": {
                            "index": idx,
                            "row": row_obj,
                            "x_header": parsed.headers[x_mid_i] if x_mid_i is not None else None,
                            "y_header": parsed.headers[y_i] if y_i is not None else None,
                            "source": "hepdata_csv",
                        },
                    }
                )

            db.bulk_insert_bins(figure_id, bins)
            inserted_bins += len(bins)

        except Exception as e:
            msg = f"CSV ingest failed for {f.name}: {e}"
            logger.error(msg)
            errors.append(msg)

    return {
        "paper_id": paper_id,
        "record_id": record_id,
        "version": version,
        "tables_found": len(files),
        "figures_inserted": inserted_figures,
        "bins_inserted": inserted_bins,
        "errors": errors,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv-dir", required=True)
    p.add_argument("--paper-id", type=int, required=True)
    p.add_argument("--record", default=None)
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--max-tables", type=int, default=None)
    args = p.parse_args()

    result = ingest_csv_dir(
        csv_dir=args.csv_dir,
        paper_id=args.paper_id,
        record_id=args.record,
        version=args.version,
        max_tables=args.max_tables,
    )
    print(result)


if __name__ == "__main__":
    main()
