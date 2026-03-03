# scripts/answer.py
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from database.db_manager import DatabaseManager
from utils.logger import logger
from utils.physics_intent import parse_physics_intent
from utils.extractors import parse_mass_to_gev, choose_limit_column, nearest_point

from scripts.retrieve_figures import es_search, rerank
from utils.hepdata_plotter import plot_hepdata_table
from utils.hepdata_plotter import load_bins_wide_dataframe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    p.add_argument("--plot-dir", default="outputs/plots")
    p.add_argument("--out", default="outputs/answer.json")
    p.add_argument("--topk", type=int, default=20)
    args = p.parse_args()

    question = args.question
    
    # Use new physics-aware intent parser
    physics_intent = parse_physics_intent(question)
    legacy_intent = physics_intent.legacy_intent

    logger.info(f"Physics intent: observable={physics_intent.observable.value}, "
               f"dim={physics_intent.dimensionality}D, requires_figure={physics_intent.requires_figure}")
    
    if physics_intent.target_parameters:
        for param in physics_intent.target_parameters:
            logger.info(f"  Extracted parameter: {param.param_type.value}={param.value} {param.unit or ''}")

    # 1) retrieve + rerank
    candidates = es_search(question, size=args.topk)
    ranked = rerank(question, candidates)

    if not ranked:
        raise SystemExit("No figure candidates found in ES. Did you run index_figures_to_es?")

    best = ranked[0][1]
    paper_id = int(best["paper_id"])
    figure_id = int(best["figure_id"])

    logger.info(f"✅ Selected paper_id={paper_id} figure_id={figure_id} type={best.get('figure_type')}")
    logger.info(f"caption: {best.get('caption')}")

    # 2) plot (type-aware via PlotFactory inside plot_hepdata_table)
    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    out_html = plot_dir / f"paper{paper_id}_fig{figure_id}.html"

    plot_res = plot_hepdata_table(
        paper_id=paper_id,
        table_number=None,
        figure_id=figure_id,
        out_path=str(out_html),
    )

    # 3) numeric extraction (use physics_intent parameters)
    numeric = None
    evidence: Dict[str, Any] = {}

    # Get target mass from physics_intent or parse from question
    x_target_gev = None
    for param in physics_intent.target_parameters:
        if param.param_type.value == "mass" and param.value is not None:
            x_target_gev = param.value
            break
    
    if x_target_gev is None:
        x_target_gev = parse_mass_to_gev(question)
    
    if x_target_gev is not None and legacy_intent in ("limit_1d", "efficiency"):
        db = DatabaseManager()
        df = load_bins_wide_dataframe(db, figure_id)

        # x column
        x_col = "_x_mid" if "_x_mid" in df.columns else str(df.columns[0])
        df[x_col] = pd.to_numeric(df[x_col], errors="coerce")

        # choose y column (generic helper)
        y_col = choose_limit_column(df, question)
        if y_col in df.columns:
            df[y_col] = pd.to_numeric(df[y_col], errors="coerce")

            clean = df.dropna(subset=[x_col, y_col]).sort_values(x_col)
            if len(clean) > 0:
                x_near, idx = nearest_point(clean, x_col, x_target_gev)
                y_val = float(clean.loc[idx, y_col])

                numeric = {
                    "x_target_gev": float(x_target_gev),
                    "x_used": float(x_near),
                    "y_col": str(y_col),
                    "y_value": float(y_val),
                }
                evidence = {
                    "row_index": int(idx),
                    "x_col": str(x_col),
                    "figure_type": best.get("figure_type"),
                    "available_columns": [str(c) for c in df.columns],
                }

    # 4) write bundle
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "question": question,
        "physics_intent": physics_intent.to_dict(),  # NEW: Full physics intent
        "legacy_intent": legacy_intent,  # Backwards compatibility
        "selected": {
            "paper_id": paper_id,
            "figure_id": figure_id,
            "caption": best.get("caption"),
            "tags": best.get("tags"),
            "figure_type": best.get("figure_type"),
        },
        "plot": {
            "html": str(out_html),
            "plot_res": plot_res,
        },
        "numeric_answer": numeric,
        "evidence": evidence,
        "top_candidates": [
            {
                "paper_id": int(c.get("paper_id")),
                "figure_id": int(c.get("figure_id")),
                "figure_type": c.get("figure_type"),
                "caption": c.get("caption"),
                "score": float(s),
                "es_score": float(c.get("_score", 0.0)),
            }
            for s, c in ranked[:5]
        ],
    }

    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"✅ Wrote answer bundle: {out}")


if __name__ == "__main__":
    main()
