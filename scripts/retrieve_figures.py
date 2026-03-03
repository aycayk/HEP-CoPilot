# scripts/retrieve_figures.py
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Tuple

import requests

from utils.figure_tagger import extract_keywords
from utils.physics_intent import parse_physics_intent, PhysicsIntent
from utils.figure_classifier import classify_figure_type_v2, validate_figure_question_match
from utils.logger import logger

ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
ES_INDEX = os.getenv("ES_FIGURE_INDEX", "hep-figures")


def es_search(query: str, size: int = 10) -> List[Dict[str, Any]]:
    body = {
        "size": size,
        "_source": [
            "paper_id",
            "figure_id",
            "caption",
            "observable",
            "hepdata_name",
            "columns",
            "tags",
            "figure_type",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
        ],
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["caption^3", "hepdata_name^3", "observable^2", "columns^2", "tags^4", "figure_type^2"],
                "type": "best_fields",
            }
        },
    }
    r = requests.post(f"{ES_HOST}/{ES_INDEX}/_search", json=body, timeout=30)
    r.raise_for_status()
    hits = r.json().get("hits", {}).get("hits", [])

    out = []
    for h in hits:
        src = h.get("_source", {})
        src["_score"] = float(h.get("_score", 0.0))
        out.append(src)
    return out


def rerank(question: str, candidates: List[Dict[str, Any]]) -> List[Tuple[float, Dict[str, Any]]]:
    """
    Rerank figure candidates using physics-aware intent matching.
    
    Uses the new PhysicsIntent system for more precise figure type matching.
    Includes CRITICAL theory vs limit discrimination.
    """
    q_lower = question.lower()
    qkeys = extract_keywords(question)
    
    # Use new physics intent parser
    physics_intent = parse_physics_intent(question)
    legacy_intent = physics_intent.legacy_intent
    expected_figure_type = physics_intent.evidence.figure_type

    ranked: List[Tuple[float, Dict[str, Any]]] = []
    for c in candidates:
        base = float(c.get("_score", 0.0))
        score = base

        tags = set(c.get("tags") or [])
        cols = " ".join(c.get("columns") or []).lower()
        cap = (c.get("caption") or "").lower()
        ftype = (c.get("figure_type") or "").lower()

        # ─────────────────────────────────────────────────────────────────
        # CRITICAL: Multi-label classification with theory detection
        # ─────────────────────────────────────────────────────────────────
        classification = classify_figure_type_v2(
            caption=c.get("caption") or "",
            observable=c.get("observable") or "",
            columns=c.get("columns") or [],
            tags=list(tags),
        )
        
        # Validate figure-question match
        is_valid, match_reason = validate_figure_question_match(
            question_intent=physics_intent.observable.value,
            figure_classification=classification
        )
        
        # ─────────────────────────────────────────────────────────────────
        # HARD PENALTY: Theory-only figures for limit questions
        # ─────────────────────────────────────────────────────────────────
        if classification.is_theory_only and physics_intent.observable.value.startswith("limit"):
            score -= 15.0  # Severe penalty - almost never select
            logger.debug(f"Theory-only penalty applied to figure {c.get('figure_id')}")
        
        if not is_valid:
            score -= 10.0  # Strong penalty for mismatched figures
            logger.debug(f"Figure mismatch: {match_reason}")
        
        # Moderate penalty for theory overlay (need careful column selection)
        if classification.has_theory_overlay and physics_intent.observable.value.startswith("limit"):
            score -= 2.0  # Mild penalty - still usable with care
            c['_warnings'] = c.get('_warnings', []) + [match_reason]
        
        # keyword/tag overlap
        score += 2.5 * len(qkeys & tags)

        # expected/observed boosts (generic, not per-question)
        if "observed" in q_lower and "observed" in cols:
            score += 1.5
        if "expected" in q_lower and ("expected" in cols or "median expected" in cols):
            score += 1.5

        # ─────────────────────────────────────────────────────────────────
        # Use physics_intent for precise figure type matching
        # ─────────────────────────────────────────────────────────────────
        if expected_figure_type:
            expected_ftype = expected_figure_type.value.lower()
            if ftype == expected_ftype:
                score += 8.0  # Strong boost for exact match
            elif ftype.startswith(expected_ftype.split("_")[0]):
                score += 4.0  # Partial match (e.g., limit_1d_band vs limit_1d_lines)
        
        # Legacy intent matching (backwards compatibility)
        if legacy_intent == "limit_1d":
            if ftype in ("limit_1d_band", "limit_1d_lines", "limit_1d_observed_only"):
                score += 6.0
            if ftype == "exclusion_2d":
                score -= 6.0
            if ftype == "efficiency":
                score -= 4.0
            # Extra theory penalty (belt-and-suspenders)
            if ftype == "theory_xsec":
                score -= 12.0

        if legacy_intent == "exclusion_2d":
            if ftype == "exclusion_2d":
                score += 6.0
            else:
                score -= 3.0

        if legacy_intent == "efficiency":
            if ftype == "efficiency":
                score += 6.0
            elif "efficien" in cap:
                score += 2.0
            else:
                score -= 2.0

        # generic penalty for 2D if question is clearly 1D
        if physics_intent.dimensionality == 1 and ("two-dimensional" in cap or "two dimensional" in cap or "2d" in cap):
            score -= 3.0
        
        # Boost if physics process matches
        if physics_intent.physics_process:
            process = physics_intent.physics_process.lower()
            if process in cap or process in tags:
                score += 3.0
        
        # Store classification for downstream use
        c['_classification'] = classification.to_dict()

        ranked.append((score, c))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()

    cand = es_search(args.question, size=max(args.topk, 20))
    ranked = rerank(args.question, cand)[: args.topk]

    # Show physics intent details
    physics_intent = parse_physics_intent(args.question)
    logger.info(f"Physics intent: observable={physics_intent.observable.value}, "
               f"dim={physics_intent.dimensionality}D, legacy={physics_intent.legacy_intent}")
    if physics_intent.target_parameters:
        for p in physics_intent.target_parameters:
            logger.info(f"  Parameter: {p.param_type.value}={p.value} {p.unit or ''}")
    
    for s, c in ranked:
        logger.info(
            f"score={s:.2f} es={c.get('_score',0):.2f} paper={c['paper_id']} fig={c['figure_id']} "
            f"type={c.get('figure_type')} tags={c.get('tags')}"
        )
        logger.info(f"  {c.get('caption')}")


if __name__ == "__main__":
    main()
