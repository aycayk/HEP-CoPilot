# scripts/index_figures_to_es.py
from __future__ import annotations

import argparse
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import requests

from database.db_manager import DatabaseManager
from utils.logger import logger
from utils.figure_tagger import tag_figure
from utils.figure_classifier import classify_figure_type


def json_safe(x):
    """Recursively make obj JSON-compliant: convert NaN/Inf -> None."""
    if x is None:
        return None
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (int, str, bool)):
        return x
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    try:
        if hasattr(x, "item"):  # numpy scalar
            return json_safe(x.item())
    except Exception:
        pass
    return str(x)


ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
ES_INDEX = os.getenv("ES_FIGURE_INDEX", "hep-figures")


def es_request(method: str, path: str, json: Optional[dict] = None) -> dict:
    url = f"{ES_HOST}{path}"
    r = requests.request(method, url, json=json, timeout=30)
    r.raise_for_status()
    return r.json() if r.content else {}


def ensure_index(*, recreate: bool = False) -> None:
    if recreate:
        try:
            es_request("DELETE", f"/{ES_INDEX}")
        except Exception:
            pass

    body = {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "paper_id": {"type": "integer"},
                "figure_id": {"type": "integer"},
                "caption": {"type": "text"},
                "observable": {"type": "text"},
                "hepdata_name": {"type": "text"},
                "hepdata_file": {"type": "keyword"},
                "table_doi": {"type": "keyword"},
                "columns": {"type": "keyword"},
                "tags": {"type": "keyword"},
                "figure_type": {"type": "keyword"},
                "x_min": {"type": "double"},
                "x_max": {"type": "double"},
                "y_min": {"type": "double"},
                "y_max": {"type": "double"},
            }
        },
    }

    try:
        es_request("PUT", f"/{ES_INDEX}", json=body)
        logger.info(f"✅ Created ES index: {ES_INDEX}")
    except requests.HTTPError as e:
        # already exists
        if e.response is not None and e.response.status_code == 400:
            logger.info(f"ℹ️ ES index already exists: {ES_INDEX}")
        else:
            raise


def _extract_columns_from_bins(bin_rows: List[Dict[str, Any]]) -> List[str]:
    for r in bin_rows:
        bd = r.get("bin_data") or {}
        header = bd.get("header") or []
        if header:
            return [str(h) for h in header]
    return []


def _compute_ranges(bin_rows: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    xs = []
    ys = []
    for r in bin_rows:
        x = r.get("x_mid")
        y = r.get("y_value")
        try:
            if x is not None:
                xs.append(float(x))
        except Exception:
            pass
        try:
            if y is not None:
                ys.append(float(y))
        except Exception:
            pass

    x_min = min(xs) if xs else None
    x_max = max(xs) if xs else None
    y_min = min(ys) if ys else None
    y_max = max(ys) if ys else None
    return x_min, x_max, y_min, y_max


def index_all_figures(limit: Optional[int] = None) -> int:
    db = DatabaseManager()

    fig_rows = db.execute_query(
        """
        SELECT figure_id, paper_id, caption, observable, metadata
        FROM hep_figures
        ORDER BY paper_id ASC, figure_id ASC
        """
    )

    if limit is not None:
        fig_rows = fig_rows[:limit]

    n = 0
    for fig in fig_rows:
        figure_id = int(fig["figure_id"])
        paper_id = int(fig["paper_id"])
        caption = fig.get("caption") or ""
        observable = fig.get("observable") or ""
        md = fig.get("metadata") or {}

        bin_rows = db.execute_query(
            """
            SELECT x_mid, y_value, bin_data
            FROM hep_bins
            WHERE figure_id = %s
            ORDER BY x_mid ASC NULLS LAST
            LIMIT 300
            """,
            (figure_id,),
        )

        columns = _extract_columns_from_bins(bin_rows)
        x_min, x_max, y_min, y_max = _compute_ranges(bin_rows)

        hepdata_name = md.get("name") or ""
        hepdata_file = md.get("file") or md.get("data_file") or ""
        table_doi = md.get("table_doi") or ""

        tags = tag_figure(caption, observable, columns, hepdata_name)

        # NEW: determine figure type deterministically
        figure_type = classify_figure_type(
            caption=caption,
            observable=observable,
            columns=columns,
            tags=tags,
        )

        doc = {
            "paper_id": paper_id,
            "figure_id": figure_id,
            "caption": caption,
            "observable": observable,
            "hepdata_name": hepdata_name,
            "hepdata_file": hepdata_file,
            "table_doi": table_doi,
            "columns": columns,
            "tags": tags,
            "figure_type": figure_type,
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
        }

        es_request("PUT", f"/{ES_INDEX}/_doc/{figure_id}", json=json_safe(doc))
        n += 1

    # refresh ONCE
    es_request("POST", f"/{ES_INDEX}/_refresh")
    logger.info(f"✅ Indexed {n} figures into {ES_INDEX}")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recreate", action="store_true", help="Drop & recreate ES index")
    p.add_argument("--limit", type=int, default=None, help="Limit number of figures indexed")
    args = p.parse_args()

    ensure_index(recreate=args.recreate)
    index_all_figures(limit=args.limit)


if __name__ == "__main__":
    main()
