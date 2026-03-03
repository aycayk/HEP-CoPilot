# utils/hepdata_plotter.py
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from database.db_manager import DatabaseManager
from utils.logger import logger
from utils.es_logger import log_event
from utils.figure_classifier import classify_figure_type
from utils.plot_factory import plot_from_bins_dataframe


def _load_hepdata_figure_id(*, db: DatabaseManager, paper_id: int, table_number: int) -> Optional[int]:
    rows = db.execute_query(
        """
        SELECT figure_id
        FROM hep_figures
        WHERE paper_id = %s
          AND ((metadata->>'table_number') = %s OR (metadata->>'table_csv') = %s)
        ORDER BY figure_id ASC
        LIMIT 1
        """,
        (paper_id, str(table_number), f"Table{table_number}.csv"),
    )
    if not rows:
        return None
    return int(rows[0]["figure_id"])


def load_bins_wide_dataframe(db: DatabaseManager, figure_id: int) -> pd.DataFrame:
    """
    Load bin data for a figure and merge multi-block HEPData records into a single wide DataFrame.
    
    HEPData CSV files often contain multiple blocks (Expected, Observed, Theory) with different
    column sets but the same x values. This function merges them by x_mid value.
    """
    from utils.plot_factory import merge_bins_to_wide_df
    
    bin_rows = db.execute_query(
        """
        SELECT x_mid, bin_data
        FROM hep_bins
        WHERE figure_id = %s
        ORDER BY x_mid ASC NULLS LAST
        """,
        (figure_id,),
    )
    
    if not bin_rows:
        raise ValueError(f"No bin_data rows for figure_id={figure_id}")
    
    # Convert to list of dicts for merge function
    bins = [dict(r) for r in bin_rows]
    
    # Use the new merge function that handles multi-block data
    df = merge_bins_to_wide_df(bins)
    
    if df.empty:
        raise ValueError(f"No parseable bin_data rows for figure_id={figure_id}")
    
    return df


def plot_hepdata_table(*, paper_id: int, table_number: Optional[int], figure_id: Optional[int], out_path: str) -> Dict[str, Any]:
    db = DatabaseManager()

    if figure_id is None:
        if table_number is None:
            raise ValueError("Provide --table or --figure-id")
        figure_id = _load_hepdata_figure_id(db=db, paper_id=paper_id, table_number=table_number)
        if figure_id is None:
            raise ValueError(f"Could not find HEPData table {table_number} for paper_id={paper_id}")

    fig_rows = db.execute_query(
        """
        SELECT figure_id, caption, observable, y_variables, metadata
        FROM hep_figures
        WHERE figure_id = %s AND paper_id = %s
        LIMIT 1
        """,
        (figure_id, paper_id),
    )
    if not fig_rows:
        raise ValueError(f"Figure not found: figure_id={figure_id} paper_id={paper_id}")

    fig_row = fig_rows[0]
    md = fig_row.get("metadata") or {}

    df = load_bins_wide_dataframe(db, figure_id)

    # infer columns list from first row keys (except _x_mid)
    columns = [c for c in df.columns if c != "_x_mid"]

    # tags are not available here; keep empty (indexer has it)
    figure_type = classify_figure_type(
        caption=str(fig_row.get("caption") or ""),
        observable=str(fig_row.get("observable") or ""),
        columns=[str(c) for c in columns],
        tags=[],
    )

    title = fig_row.get("caption") or fig_row.get("observable") or f"HEPData figure {figure_id}"
    
    # [POLISH] Labels
    x_override = fig_row.get('observable')
    y_override = None
    y_vars = fig_row.get('y_variables')
    if y_vars and isinstance(y_vars, list) and len(y_vars) > 0:
        y_override = str(y_vars[0])

    fig, pres = plot_from_bins_dataframe(
        df,
        title=title,
        figure_type=figure_type,
        y_log=True,
        x_label_override=x_override,
        y_label_override=y_override,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")

    # --- Elasticsearch event log ---
    try:
        log_event(
            index=os.getenv("ES_INDEX", "hep-copilot-logs"),
            doc={
                "event": "plot_generated",
                "paper_id": paper_id,
                "figure_id": figure_id,
                "figure_type": figure_type,
                "hepdata_file": md.get("file") or md.get("data_file"),
                "hepdata_name": md.get("name"),
                "table_doi": md.get("table_doi"),
                "out_html": str(out),
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "y_cols_used": pres.y_cols_used,
            },
        )
    except Exception:
        pass

    logger.info(f"✅ Wrote plot: {out}")

    return {
        "paper_id": paper_id,
        "figure_id": figure_id,
        "out": str(out),
        "caption": fig_row.get("caption"),
        "observable": fig_row.get("observable"),
        "rows": len(df),
        "columns": list(df.columns),
        "figure_type": figure_type,
        "y_cols_used": pres.y_cols_used,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paper-id", type=int, required=True)
    p.add_argument("--table", type=int, default=None, help="HEPData table number (TableN.csv)")
    p.add_argument("--figure-id", type=int, default=None, help="hep_figures.figure_id")
    p.add_argument("--out", required=True, help="Output HTML path")
    args = p.parse_args()

    res = plot_hepdata_table(paper_id=args.paper_id, table_number=args.table, figure_id=args.figure_id, out_path=args.out)
    print(res)


if __name__ == "__main__":
    main()
