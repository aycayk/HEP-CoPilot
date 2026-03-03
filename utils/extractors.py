# utils/extractors.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class ExtractionResult:
    """Result of a nearest-point extraction with range information."""
    x_used: float
    idx: int
    x_requested: float
    x_min: float
    x_max: float
    is_extrapolation: bool
    distance_fraction: float  # how far from nearest point relative to data range
    
    def to_dict(self) -> dict:
        return {
            "x_requested": self.x_requested,
            "x_used": self.x_used,
            "data_range": [self.x_min, self.x_max],
            "is_extrapolation": self.is_extrapolation,
            "distance_fraction": round(self.distance_fraction, 4),
        }


class ExtrapolationError(ValueError):
    """Raised when requested value is outside data range and extrapolation not allowed."""
    pass


def parse_mass_to_gev(question: str) -> Optional[float]:
    q = question.lower()
    # 1 tev -> 1000 gev
    m = re.search(r"(\d+(\.\d+)?)\s*tev", q)
    if m:
        return float(m.group(1)) * 1000.0
    m = re.search(r"(\d+(\.\d+)?)\s*gev", q)
    if m:
        return float(m.group(1))
    # "m = 30" default GeV for your use-cases
    m = re.search(r"m\s*=\s*(\d+(\.\d+)?)", q)
    if m:
        return float(m.group(1))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Column selection with theory curve exclusion
# ─────────────────────────────────────────────────────────────────────────────

# Patterns that indicate theory predictions (NOT limits)
THEORY_PENALTY_PATTERNS = [
    "theory", "nlo", "nnlo", "nnll", "prediction", "cross section", 
    "xsec", "σ_theory", "sigma_th", "σ_prod", "production"
]

# Patterns that STRONGLY indicate limit columns
LIMIT_STRONG_PATTERNS = ["limit", "95%", "cl", "upper bound", "exclusion"]

# Patterns that indicate limit columns ONLY when combined with LIMIT_STRONG_PATTERNS
LIMIT_WEAK_PATTERNS = ["observed", "expected", "median"]


def _score_column_for_limit(col_name: str) -> float:
    """
    Score a column name for limit extraction.
    Higher = better for limits. Negative = theory (avoid).
    
    IMPORTANT: "expected" and "observed" alone don't guarantee limit column.
    They must appear with "limit", "95%", "CL" etc to get full boost.
    """
    name = col_name.lower()
    score = 0.0
    
    # Check for strong limit indicators
    has_strong_limit = any(p in name for p in LIMIT_STRONG_PATTERNS)
    has_weak_limit = any(p in name for p in LIMIT_WEAK_PATTERNS)
    
    # Strong boost for "upper limit" or "95% CL limit"
    if "upper" in name and "limit" in name:
        score += 6.0
    elif has_strong_limit:
        score += 4.0
    
    # Weak indicators only get boost if combined with strong indicator
    if has_weak_limit:
        if has_strong_limit:
            score += 3.0  # Full boost: "expected limit", "observed upper limit"
        else:
            score += 0.5  # Minimal boost: "expected background" should not score high
    
    # Penalty for theory indicators (strong)
    for pattern in THEORY_PENALTY_PATTERNS:
        if pattern in name:
            score -= 5.0
    
    # Extra penalty for obvious non-limit columns
    if "background" in name or "signal" in name or "efficiency" in name:
        score -= 3.0
    
    return score


def choose_limit_column(
    df: pd.DataFrame, 
    question: str,
    exclude_theory: bool = True,
    verbose: bool = False
) -> str:
    """
    Choose the best column for limit extraction.
    
    Args:
        df: DataFrame with limit data
        question: User question for context
        exclude_theory: If True, penalize theory-like columns
        verbose: If True, return debug info
        
    Returns:
        Best column name for limit extraction
        
    Raises:
        ValueError: If no suitable column found
    """
    q = question.lower()
    candidates = []
    
    for c in df.columns:
        col_lower = c.lower()
        score = 0.0
        
        # Question context: "observed" in question boosts observed columns
        # But ONLY if column also has limit-like indicators
        has_limit_indicator = any(p in col_lower for p in LIMIT_STRONG_PATTERNS)
        
        if "observ" in q and "observ" in col_lower:
            score += 5.0 if has_limit_indicator else 1.0
        
        # Question context: "expected" in question boosts expected columns  
        if "expect" in q and "expect" in col_lower:
            score += 5.0 if has_limit_indicator else 1.0
        
        # Column intrinsic score
        if exclude_theory:
            score += _score_column_for_limit(c)
        else:
            # Even without exclusion, still prefer limit columns
            for pattern in LIMIT_POSITIVE_PATTERNS:
                if pattern in col_lower:
                    score += 1.0
        
        candidates.append((c, score))
    
    if not candidates:
        raise ValueError(f"No columns available in: {list(df.columns)}")
    
    # Sort by score descending
    candidates.sort(key=lambda x: x[1], reverse=True)
    
    if verbose:
        print(f"Column scores: {candidates[:5]}")
    
    best_col, best_score = candidates[0]
    
    # Warn if best column still looks like theory
    if best_score < 0:
        import logging
        logging.warning(
            f"Best column '{best_col}' has negative score ({best_score}), "
            "may be theory prediction rather than limit"
        )
    
    return best_col


# ─────────────────────────────────────────────────────────────────────────────
# Nearest point extraction with extrapolation guard
# ─────────────────────────────────────────────────────────────────────────────

def nearest_point(
    df: pd.DataFrame, 
    x_col: str, 
    x_target: float,
    *,
    max_extrapolation_fraction: float = 0.1,
    allow_extrapolation: bool = False,
) -> ExtractionResult:
    """
    Find nearest data point to target x value with extrapolation guard.
    
    Args:
        df: DataFrame with data
        x_col: Column name for x values
        x_target: Target x value to find
        max_extrapolation_fraction: Maximum allowed distance as fraction of data range
                                    (only matters if allow_extrapolation=True)
        allow_extrapolation: If False, raises error for out-of-range targets
        
    Returns:
        ExtractionResult with full range information
        
    Raises:
        ExtrapolationError: If target is outside data range and extrapolation not allowed
        ValueError: If x column is not numeric
    """
    xs = pd.to_numeric(df[x_col], errors="coerce")
    if xs.isna().all():
        raise ValueError(f"x column '{x_col}' is not numeric")
    
    xs_valid = xs.dropna()
    if len(xs_valid) == 0:
        raise ValueError(f"x column '{x_col}' has no valid numeric values")
    
    x_min = float(xs_valid.min())
    x_max = float(xs_valid.max())
    data_range = x_max - x_min
    
    # Guard against zero/tiny range
    if data_range < 1e-10:
        # Single point or constant x - can only match exactly
        if abs(x_target - x_min) < 1e-10:
            idx = xs_valid.index[0]
            return ExtractionResult(
                x_used=float(xs_valid.iloc[0]),
                idx=int(idx),
                x_requested=x_target,
                x_min=x_min,
                x_max=x_max,
                is_extrapolation=False,
                distance_fraction=0.0,
            )
        else:
            raise ExtrapolationError(
                f"Data has single point at x={x_min}, cannot extrapolate to x={x_target}"
            )
    
    # Check if target is outside data range
    is_extrapolation = (x_target < x_min) or (x_target > x_max)
    
    # Calculate distance to nearest edge as fraction of range
    if x_target < x_min:
        distance_to_range = x_min - x_target
    elif x_target > x_max:
        distance_to_range = x_target - x_max
    else:
        distance_to_range = 0.0
    
    distance_fraction = distance_to_range / data_range
    
    # Extrapolation check
    if is_extrapolation and not allow_extrapolation:
        raise ExtrapolationError(
            f"Target x={x_target} is outside data range [{x_min}, {x_max}]. "
            f"Distance: {distance_fraction*100:.1f}% of data range. "
            f"Set allow_extrapolation=True to use nearest point anyway."
        )
    
    if is_extrapolation and distance_fraction > max_extrapolation_fraction:
        raise ExtrapolationError(
            f"Target x={x_target} is too far from data range [{x_min}, {x_max}]. "
            f"Distance: {distance_fraction*100:.1f}% exceeds max {max_extrapolation_fraction*100:.0f}%. "
        )
    
    # Find nearest point
    idx = (xs - x_target).abs().idxmin()
    x_used = float(xs.loc[idx])
    
    # Also calculate distance to actual used point
    actual_distance_fraction = abs(x_used - x_target) / data_range
    
    return ExtractionResult(
        x_used=x_used,
        idx=int(idx),
        x_requested=x_target,
        x_min=x_min,
        x_max=x_max,
        is_extrapolation=is_extrapolation,
        distance_fraction=actual_distance_fraction,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Legacy compatibility wrappers (deprecated)
# ─────────────────────────────────────────────────────────────────────────────

def nearest_point_legacy(df: pd.DataFrame, x_col: str, x_target: float) -> Tuple[float, int]:
    """
    DEPRECATED: Use nearest_point() with ExtractionResult.
    
    Legacy function that returns (x_used, idx) tuple without safety checks.
    """
    import warnings
    warnings.warn(
        "nearest_point_legacy is deprecated. Use nearest_point() with ExtractionResult.",
        DeprecationWarning,
        stacklevel=2
    )
    
    try:
        result = nearest_point(df, x_col, x_target, allow_extrapolation=True)
        return (result.x_used, result.idx)
    except Exception:
        # Fallback to old behavior
        xs = pd.to_numeric(df[x_col], errors="coerce")
        if xs.isna().all():
            raise ValueError("x column is not numeric")
        idx = (xs - x_target).abs().idxmin()
        return float(xs.loc[idx]), int(idx)
