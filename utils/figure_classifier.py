# utils/figure_classifier.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set


@dataclass(frozen=True)
class FigureClassification:
    """
    Multi-label figure classification result.
    
    primary_type: Main figure type (e.g., 'limit_1d_band')
    secondary_labels: Additional applicable labels (e.g., {'theory_overlay'})
    confidence: Classification confidence
    warnings: Any issues detected
    """
    primary_type: str
    secondary_labels: Set[str]
    confidence: float
    warnings: List[str]
    
    @property
    def is_theory_only(self) -> bool:
        """True if this figure contains ONLY theory predictions (no limits)."""
        return "theory_only" in self.secondary_labels
    
    @property
    def has_theory_overlay(self) -> bool:
        """True if this figure has theory curves overlaid on limits."""
        return "theory_overlay" in self.secondary_labels
    
    def to_dict(self) -> dict:
        return {
            "primary_type": self.primary_type,
            "secondary_labels": list(self.secondary_labels),
            "is_theory_only": self.is_theory_only,
            "has_theory_overlay": self.has_theory_overlay,
            "confidence": round(self.confidence, 2),
            "warnings": self.warnings,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Classification patterns
# ─────────────────────────────────────────────────────────────────────────────

# Theory indicators
THEORY_PATTERNS = [
    "theory", "nlo", "nnlo", "nnll", "prediction", "σ_th", "sigma_th",
    "cross section", "xsec", "xs ", "production", "theoretical"
]

# Limit indicators (positive signals)
LIMIT_PATTERNS = [
    "limit", "95%", "cl", "observed", "expected", "exclusion", "upper bound"
]

# Efficiency indicators
EFFICIENCY_PATTERNS = ["efficien", "acceptance", "trigger"]

# Scan/contour indicators
SCAN_PATTERNS = ["scan", "contour", "parameter space", "mass plane"]


def _has_any_pattern(text: str, patterns: List[str]) -> bool:
    """Check if text contains any of the patterns."""
    text_lower = text.lower()
    return any(p in text_lower for p in patterns)


def _count_patterns(text: str, patterns: List[str]) -> int:
    """Count how many patterns appear in text."""
    text_lower = text.lower()
    return sum(1 for p in patterns if p in text_lower)


def classify_figure_type(*, caption: str, observable: str, columns: List[str], tags: List[str]) -> str:
    """
    Return one of:
      - limit_1d_band        (expected/observed + 1σ/2σ, or plus/minus bands)
      - limit_1d_lines       (multiple 1D curves without explicit bands)
      - limit_1d_observed_only
      - exclusion_2d
      - efficiency
      - theory_xsec          (theory cross section, NOT limits)
      - acceptance
      - scan
      - other
      
    NOTE: This is the LEGACY single-label function. For multi-label classification,
    use classify_figure_type_v2() instead.
    """
    result = classify_figure_type_v2(
        caption=caption,
        observable=observable,
        columns=columns,
        tags=tags,
    )
    return result.primary_type


def classify_figure_type_v2(
    *,
    caption: str,
    observable: str,
    columns: List[str],
    tags: List[str]
) -> FigureClassification:
    """
    Multi-label figure classification with theory detection.
    
    Returns FigureClassification with:
    - primary_type: Main category
    - secondary_labels: Additional labels like 'theory_overlay', 'theory_only'
    - confidence: 0.0-1.0
    - warnings: Any classification issues
    """
    cap = (caption or "").lower()
    obs = (observable or "").lower()
    cols = " ".join([str(c) for c in (columns or [])]).lower()
    all_text = f"{cap} {obs} {cols}"
    t = set([str(x).lower() for x in (tags or [])])
    
    secondary_labels: Set[str] = set()
    warnings: List[str] = []
    confidence = 0.7  # default
    
    # ─────────────────────────────────────────────────────────────────
    # Theory detection FIRST (critical for safety)
    # ─────────────────────────────────────────────────────────────────
    has_theory_indicators = _has_any_pattern(all_text, THEORY_PATTERNS)
    has_limit_indicators = _has_any_pattern(all_text, LIMIT_PATTERNS)
    
    theory_count = _count_patterns(all_text, THEORY_PATTERNS)
    limit_count = _count_patterns(all_text, LIMIT_PATTERNS)
    
    # Theory-only: has theory but NO limit indicators
    if has_theory_indicators and not has_limit_indicators:
        secondary_labels.add("theory_only")
        primary_type = "theory_xsec"
        confidence = 0.8 if theory_count >= 2 else 0.6
        return FigureClassification(
            primary_type=primary_type,
            secondary_labels=secondary_labels,
            confidence=confidence,
            warnings=warnings,
        )
    
    # Theory overlay: has BOTH theory and limit indicators
    if has_theory_indicators and has_limit_indicators:
        secondary_labels.add("theory_overlay")
        warnings.append("Figure contains both theory predictions and limits - use limit columns only")
    
    # ─────────────────────────────────────────────────────────────────
    # 2D detection
    # ─────────────────────────────────────────────────────────────────
    if "two-dimensional" in cap or "two dimensional" in cap or "2d" in cap:
        return FigureClassification(
            primary_type="exclusion_2d",
            secondary_labels=secondary_labels,
            confidence=0.85,
            warnings=warnings,
        )
    if ("heatmap" in cap) or ("contour" in cap and "exclusion" in cap):
        return FigureClassification(
            primary_type="exclusion_2d",
            secondary_labels=secondary_labels,
            confidence=0.8,
            warnings=warnings,
        )
    # If columns look like 2D matrix (many numeric columns with one x label)
    if len(columns or []) >= 6:
        numeric_named = 0
        for c in (columns or [])[1:]:
            s = str(c).strip()
            if s.replace(".", "", 1).isdigit():
                numeric_named += 1
        if numeric_named >= 4:
            return FigureClassification(
                primary_type="exclusion_2d",
                secondary_labels=secondary_labels,
                confidence=0.75,
                warnings=warnings,
            )
    
    # ─────────────────────────────────────────────────────────────────
    # Efficiency / Acceptance
    # ─────────────────────────────────────────────────────────────────
    if "acceptance" in cap or "acceptance" in cols or "acceptance" in obs:
        return FigureClassification(
            primary_type="acceptance",
            secondary_labels=secondary_labels,
            confidence=0.8,
            warnings=warnings,
        )
    
    if "efficien" in cap or "efficien" in cols or "efficien" in obs:
        return FigureClassification(
            primary_type="efficiency",
            secondary_labels=secondary_labels,
            confidence=0.8,
            warnings=warnings,
        )
    
    # ─────────────────────────────────────────────────────────────────
    # Scan (parameter space exploration)
    # ─────────────────────────────────────────────────────────────────
    if _has_any_pattern(cap, SCAN_PATTERNS):
        # Check if it's a fixed-mass scan
        if "fixed" in cap and "mass" in cap:
            secondary_labels.add("fixed_mass")
        return FigureClassification(
            primary_type="scan",
            secondary_labels=secondary_labels,
            confidence=0.75,
            warnings=warnings,
        )
    
    # ─────────────────────────────────────────────────────────────────
    # Limit-ish figures
    # ─────────────────────────────────────────────────────────────────
    is_limit = has_limit_indicators or ("limit95" in t) or ("limit_band" in t)
    
    if is_limit:
        # band style: has 1 sigma / 2 sigma columns, or plus/minus columns
        has_band = (
            ("1" in cols and "sigma" in cols) or 
            ("s.d." in cols) or 
            ("±" in cols) or 
            ("1σ" in cols) or
            ("+1" in cols and "-1" in cols)
        )
        
        if has_band:
            return FigureClassification(
                primary_type="limit_1d_band",
                secondary_labels=secondary_labels,
                confidence=0.85,
                warnings=warnings,
            )
        
        # observed only?
        has_observed = "observed" in cols or "observed" in cap
        has_expected = "expected" in cols or "median expected" in cols
        
        if has_observed and not has_expected:
            return FigureClassification(
                primary_type="limit_1d_observed_only",
                secondary_labels=secondary_labels,
                confidence=0.75,
                warnings=warnings,
            )
        
        return FigureClassification(
            primary_type="limit_1d_lines",
            secondary_labels=secondary_labels,
            confidence=0.7,
            warnings=warnings,
        )
    
    # ─────────────────────────────────────────────────────────────────
    # Fallback
    # ─────────────────────────────────────────────────────────────────
    return FigureClassification(
        primary_type="other",
        secondary_labels=secondary_labels,
        confidence=0.5,
        warnings=["Could not determine specific figure type"],
    )


def validate_figure_question_match(
    question_intent: str,
    figure_classification: FigureClassification
) -> tuple[bool, str]:
    """
    Validate if a figure is appropriate for answering a question.
    
    Args:
        question_intent: Observable type from physics intent (e.g., 'limit_1d', 'efficiency')
        figure_classification: Classification result from classify_figure_type_v2()
        
    Returns:
        (is_valid, reason): Whether the figure matches and why/why not
    """
    ftype = figure_classification.primary_type
    
    # CRITICAL: Theory-only figures cannot answer limit questions
    if question_intent.startswith("limit") and figure_classification.is_theory_only:
        return (False, "Figure contains only theory predictions, not limits")
    
    # CRITICAL: Limit figures cannot answer efficiency questions
    if question_intent == "efficiency" and ftype.startswith("limit"):
        return (False, "Figure shows limits, not efficiency")
    
    # CRITICAL: Theory figures cannot answer exclusion questions
    if question_intent == "exclusion" and figure_classification.is_theory_only:
        return (False, "Figure contains only theory predictions, not exclusion contours")
    
    # WARN: Theory overlay figures need careful interpretation
    if question_intent.startswith("limit") and figure_classification.has_theory_overlay:
        return (True, "CAUTION: Figure has theory overlay - ensure limit columns are selected")
    
    # Match cases
    if question_intent == "limit_1d" and ftype in ("limit_1d_band", "limit_1d_lines", "limit_1d_observed_only"):
        return (True, "Good match for 1D limit question")
    
    if question_intent == "limit_2d" and ftype == "exclusion_2d":
        return (True, "Good match for 2D exclusion question")
    
    if question_intent == "efficiency" and ftype == "efficiency":
        return (True, "Good match for efficiency question")
    
    if question_intent == "acceptance" and ftype in ("acceptance", "efficiency"):
        return (True, "Good match for acceptance question")
    
    # Default: allow with warning
    return (True, f"Figure type '{ftype}' may not be optimal for '{question_intent}' question")
