# utils/plot_factory.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go


def merge_bins_to_wide_df(bins: List[Dict]) -> pd.DataFrame:
    """
    Merge multi-block HEPData bin records into a single wide DataFrame.
    
    HEPData CSV files often contain multiple blocks (Expected, Observed, Theory)
    with different column sets. This function merges them by x_mid value.
    
    Args:
        bins: List of bin records with bin_data containing header/raw/row fields
        
    Returns:
        Wide DataFrame with all columns merged, using _x_mid as index column
    """
    if not bins:
        return pd.DataFrame()
    
    # Group by header tuple (each unique header = different block)
    series_data: Dict[tuple, Dict] = {}
    for row in bins:
        bd = row.get('bin_data') or {}
        if not bd:
            continue
        header = tuple(bd.get('header', []))
        raw = bd.get('raw', [])
        x_mid = row.get('x_mid')
        
        if header not in series_data:
            series_data[header] = {'header': list(header), 'rows': {}}
        if x_mid is not None:
            series_data[header]['rows'][x_mid] = raw
    
    if not series_data:
        return pd.DataFrame()
    
    # Get all unique x_mid values
    all_x = set()
    for data in series_data.values():
        all_x.update(data['rows'].keys())
    x_values = sorted(all_x)
    
    # Build merged DataFrame
    merged: Dict[str, List] = {'_x_mid': x_values}
    
    # Sort header sets by column count descending (prefer richer blocks)
    sorted_headers = sorted(series_data.keys(), key=lambda h: -len(h))
    
    for headers in sorted_headers:
        data = series_data[headers]
        header_list = data['header']
        rows = data['rows']
        
        # Skip first column (x) - we already have _x_mid
        for col_idx in range(1, len(header_list)):
            col_name = header_list[col_idx]
            # Avoid duplicate column names
            if col_name in merged:
                continue
            
            col_values = []
            for x in x_values:
                if x in rows and col_idx < len(rows[x]):
                    try:
                        col_values.append(float(rows[x][col_idx]))
                    except (ValueError, TypeError):
                        col_values.append(None)
                else:
                    col_values.append(None)
            merged[col_name] = col_values
    
    return pd.DataFrame(merged)


class BandMode(Enum):
    """How band columns should be interpreted."""
    DELTA = "delta"          # Column values are +/- offsets from central
    ABSOLUTE = "absolute"    # Column values are absolute y values
    UNKNOWN = "unknown"      # Cannot determine - skip band drawing


@dataclass(frozen=True)
class PlotResult:
    """Result of plot generation with band information for citation chain."""
    figure_type: str
    x_col: str
    y_cols_used: List[str]
    band_mode: BandMode = BandMode.UNKNOWN
    warnings: List[str] = ()
    # NEW: 2σ band support
    has_1sigma: bool = False
    has_2sigma: bool = False
    band_cols: Dict[str, str] = None  # {"one_plus": "...", "two_minus": "..."}
    
    def to_dict(self) -> dict:
        return {
            "figure_type": self.figure_type,
            "x_col": self.x_col,
            "y_cols_used": self.y_cols_used,
            "band_mode": self.band_mode.value,
            "warnings": list(self.warnings),
            "has_1sigma": self.has_1sigma,
            "has_2sigma": self.has_2sigma,
            "band_cols": self.band_cols or {},
        }


def _to_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _guess_x_col(df: pd.DataFrame) -> str:
    if "_x_mid" in df.columns and df["_x_mid"].notna().any():
        return "_x_mid"
    # fallback: first column
    return str(df.columns[0])


def _find_first_col(df: pd.DataFrame, predicates: List) -> Optional[str]:
    cols = list(df.columns)
    for c in cols:
        s = str(c).lower()
        ok = True
        for p in predicates:
            if not p(s):
                ok = False
                break
        if ok:
            return c
    return None


def _infer_band_mode(
    df: pd.DataFrame,
    central_col: str,
    plus_col: Optional[str],
    minus_col: Optional[str]
) -> Tuple[BandMode, List[str]]:
    """
    Infer whether band columns are deltas or absolute values.
    
    Heuristics (conservative - returns UNKNOWN if ambiguous):
    - Column name hints: "s.d.", "delta", "+/-" → DELTA
    - Column name hints: "upper", "lower", "band" → ABSOLUTE
    - Values: |plus| << |central| → DELTA
    - Values: plus > central for all rows → ABSOLUTE (upper band)
    - Ambiguous → UNKNOWN (safe fallback, no band fill)
    
    Returns (mode, warnings)
    """
    warnings = []
    
    if plus_col is None or central_col is None:
        return BandMode.UNKNOWN, ["Missing plus or central column"]
    
    try:
        central = _to_numeric_series(df, central_col).dropna()
        plus = _to_numeric_series(df, plus_col).dropna()
        
        if len(central) < 3 or len(plus) < 3:
            return BandMode.UNKNOWN, ["Insufficient data points for band inference"]
        
        # Use median for robustness against outliers
        central_median = central.abs().median()
        plus_median = plus.median()
        plus_abs_median = plus.abs().median()
        
        # Check column names for hints
        plus_name_lower = str(plus_col).lower()
        
        # Strong DELTA hints - must be specific patterns, not just "+"
        delta_patterns = [
            "s.d. +", "s.d. -", "sd. +", "sd. -",
            "1 s.d.", "2 s.d.", "1s.d.", "2s.d.",
            "delta", "d+", "d-", "err +", "err -", "unc +", "unc -",
        ]
        has_delta_hint = any(p in plus_name_lower for p in delta_patterns)
        
        # Strong ABSOLUTE hints - must be compound patterns
        absolute_patterns = [
            "upper band", "lower band", 
            "upper limit", "lower limit",
            "sigma expected", "σ expected",
            "band upper", "band lower",
        ]
        has_absolute_hint = any(p in plus_name_lower for p in absolute_patterns)
        
        # ─────────────────────────────────────────────────────────────────
        # Decision logic (conservative - prefer UNKNOWN over wrong guess)
        # ─────────────────────────────────────────────────────────────────
        
        # Case 1: Clear column name hints
        if has_delta_hint and not has_absolute_hint:
            return BandMode.DELTA, []
        
        if has_absolute_hint and not has_delta_hint:
            # Even with absolute hint, verify ordering (plus > central > minus)
            if minus_col is not None:
                minus = _to_numeric_series(df, minus_col).dropna()
                if len(minus) >= 3:
                    plus_gt_central = (plus > central.loc[plus.index]).mean()
                    minus_lt_central = (minus < central.loc[minus.index]).mean()
                    if plus_gt_central < 0.6 or minus_lt_central < 0.6:
                        return BandMode.UNKNOWN, [
                            f"Absolute hint found but ordering check failed "
                            f"(plus>central={plus_gt_central:.0%}, minus<central={minus_lt_central:.0%})"
                        ]
            return BandMode.ABSOLUTE, []
        
        # Case 2: Value-based inference
        if central_median < 1e-10:
            return BandMode.UNKNOWN, ["Central values too small for ratio inference"]
        
        ratio = plus_abs_median / central_median
        
        # Strong DELTA signal: plus values are much smaller than central
        if ratio < 0.3:
            return BandMode.DELTA, [f"Inferred DELTA from ratio={ratio:.2f} (plus << central)"]
        
        # Strong ABSOLUTE signal: check if plus > central consistently (upper band)
        # For absolute upper band: plus values should be > central values
        if minus_col is not None:
            minus = _to_numeric_series(df, minus_col).dropna()
            if len(minus) >= 3:
                # If plus > central > minus for most points → ABSOLUTE
                plus_gt_central = (plus > central.loc[plus.index]).mean()
                minus_lt_central = (minus < central.loc[minus.index]).mean()
                
                if plus_gt_central > 0.8 and minus_lt_central > 0.8:
                    return BandMode.ABSOLUTE, [
                        f"Inferred ABSOLUTE from value ordering (plus > central > minus)"
                    ]
        
        # Strong ABSOLUTE signal: ratio close to 1 AND plus > central
        if 0.7 < ratio < 1.5:
            plus_gt_central = (plus > central.loc[plus.index]).mean()
            if plus_gt_central > 0.8:
                return BandMode.ABSOLUTE, [f"Inferred ABSOLUTE from ratio={ratio:.2f} and ordering"]
        
        # ─────────────────────────────────────────────────────────────────
        # AMBIGUOUS → Return UNKNOWN (safe fallback)
        # ─────────────────────────────────────────────────────────────────
        warnings.append(
            f"Band mode AMBIGUOUS: ratio={ratio:.2f}, no clear name hints. "
            f"Returning UNKNOWN - band fill will be skipped for safety."
        )
        return BandMode.UNKNOWN, warnings
            
    except Exception as e:
        return BandMode.UNKNOWN, [f"Band inference error: {str(e)}"]


def _find_sigma_cols(df: pd.DataFrame) -> Tuple[
    Optional[str], Optional[str],  # expected, observed
    Optional[str], Optional[str],  # one_plus, one_minus
    Optional[str], Optional[str],  # two_plus, two_minus
    Optional[str], Optional[str],  # one_sigma_abs, two_sigma_abs
]:
    """
    Try to find all band-related columns.
    
    Returns 8 values:
      - expected median
      - observed
      - 1σ plus (delta style, e.g., "1 s.d. +")
      - 1σ minus (delta style, e.g., "1 s.d. -") 
      - 2σ plus (delta style, e.g., "2 s.d. +")
      - 2σ minus (delta style, e.g., "2 s.d. -")
      - 1σ absolute (single column style, e.g., "1 σ expected limit")
      - 2σ absolute (single column style, e.g., "2 σ expected limit")
      
    We support two common patterns:
      Pattern A: columns include:
        "Expected ...", "Observed ...", "1 s.d. +", "1 s.d. -", "2 s.d. +", "2 s.d. -"
      Pattern B: columns include:
        "Median expected ...", "Observed ...", "1 σ expected ...", "2 σ expected ..."
        (where 1σ/2σ might be absolute values not deltas)
    """
    cols_lower = {str(c).lower(): c for c in df.columns}

    def get_by_contains(substr: str) -> Optional[str]:
        for lc, orig in cols_lower.items():
            if substr in lc:
                return orig
        return None

    observed = get_by_contains("observed")
    expected = get_by_contains("expected")
    if expected is None:
        expected = get_by_contains("median expected")

    one_plus = get_by_contains("1 s.d. +") or get_by_contains("1 σ +") or get_by_contains("1sigma +")
    one_minus = get_by_contains("1 s.d. -") or get_by_contains("1 σ -") or get_by_contains("1sigma -")
    two_plus = get_by_contains("2 s.d. +") or get_by_contains("2 σ +") or get_by_contains("2sigma +")
    two_minus = get_by_contains("2 s.d. -") or get_by_contains("2 σ -") or get_by_contains("2sigma -")

    one_sigma_abs = None
    two_sigma_abs = None
    
    # pattern B: "1 sigma expected ..." (single column with absolute limit values)
    # Fixed syntax: checking for "+" or "-" not in column name
    for lc, orig in cols_lower.items():
        is_one_sigma = "1" in lc and ("sigma" in lc or "σ" in lc or "\\sigma" in lc) and "expected" in lc
        is_not_delta = "+" not in lc and "-" not in lc and "s.d." not in lc
        if is_one_sigma and is_not_delta and one_sigma_abs is None:
            one_sigma_abs = orig
            
        is_two_sigma = "2" in lc and ("sigma" in lc or "σ" in lc or "\\sigma" in lc) and "expected" in lc
        if is_two_sigma and is_not_delta and two_sigma_abs is None:
            two_sigma_abs = orig

    return (expected, observed, one_plus, one_minus, two_plus, two_minus, 
            one_sigma_abs, two_sigma_abs)


def plot_from_bins_dataframe(
    df: pd.DataFrame,
    *,
    title: str,
    figure_type: str,
    y_log: bool = True,
    x_label_override: Optional[str] = None,
    y_label_override: Optional[str] = None,
) -> Tuple[go.Figure, PlotResult]:
    """
    df comes from hep_bins bin_data parsing (wide format).
    figure_type one of: limit_1d_band, limit_1d_lines, limit_1d_observed_only, 
                        exclusion_2d, efficiency, theory_xsec, acceptance, scan, other
                        
    Now includes band mode inference and warnings for ambiguous cases.
    """
    df = df.copy()
    x_col = _guess_x_col(df)
    df[x_col] = _to_numeric_series(df, x_col)
    
    # Use overrides if available
    x_axis_title = x_label_override if x_label_override else x_col
    
    warnings: List[str] = []
    band_mode = BandMode.UNKNOWN

    if figure_type == "exclusion_2d":
        # interpret as matrix: first column is x, remaining numeric columns are y-grid labels
        x = df[x_col]
        value_cols = [c for c in df.columns if c != x_col and c != "_x_mid"]
        # keep only columns that look numeric-labeled
        numeric_cols = []
        y_labels = []
        for c in value_cols:
            s = str(c).strip()
            if s.replace(".", "", 1).isdigit():
                numeric_cols.append(c)
                y_labels.append(float(s))
        if len(numeric_cols) >= 2:
            # z: rows correspond to x points, columns correspond to y grid
            z = df[numeric_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
            fig = go.Figure(
                data=go.Heatmap(
                    x=y_labels,  # note swap: columns are y-grid labels
                    y=x,
                    z=z,
                    colorbar=dict(title="value"),
                )
            )
            # Y-axis title typically matches y_label if overridden (but here y is actually the x_col data)
            # x_col is on Y axis in this heatmap orientation? 
            # Original code: y=x (df[x_col]), so Y axis is x_col.
            # xaxis_title="grid" -> this is the column headers
            fig.update_layout(title=title, xaxis_title=y_label_override or "grid", yaxis_title=x_axis_title)
            return fig, PlotResult(figure_type=figure_type, x_col=x_col, y_cols_used=[str(c) for c in numeric_cols])

        # fallback: just scatter first numeric column
        y_col = value_cols[0] if value_cols else None
        if y_col is None:
            fig = go.Figure()
            fig.update_layout(title=title)
            return fig, PlotResult(figure_type=figure_type, x_col=x_col, y_cols_used=[])

        df[y_col] = _to_numeric_series(df, y_col)
        df = df.dropna(subset=[x_col, y_col]).sort_values(x_col)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df[x_col], y=df[y_col], mode="lines+markers", name=str(y_col)))
        fig.update_layout(title=title, xaxis_title=x_axis_title, yaxis_title=y_label_override or str(y_col))
        return fig, PlotResult(figure_type=figure_type, x_col=x_col, y_cols_used=[str(y_col)])

    # efficiency: usually one y column or multiple series columns
    if figure_type == "efficiency":
        fig = go.Figure()
        # find candidate y columns (exclude x and non-numeric)
        y_cols = [c for c in df.columns if c not in (x_col, "_x_mid")]
        used = []
        for c in y_cols[:6]:
            tmp = _to_numeric_series(df, c)
            if tmp.notna().sum() >= 3:
                used.append(str(c))
                fig.add_trace(go.Scatter(x=df[x_col], y=tmp, mode="lines+markers", name=str(c)))
        fig.update_layout(title=title, xaxis_title=x_axis_title, yaxis_title=y_label_override or "efficiency")
        return fig, PlotResult(figure_type=figure_type, x_col=x_col, y_cols_used=used)

    # limit_1d_* and generic 1D line
    # Try to locate expected/observed and sigma columns
    cols_lower = " ".join([str(c).lower() for c in df.columns])
    expected_col = None
    observed_col = None
    one_plus = None
    one_minus = None
    two_plus = None
    two_minus = None

    # Pattern A (s.d. +/-)
    for c in df.columns:
        lc = str(c).lower()
        if expected_col is None and ("expected" in lc and "sigma" not in lc and "s.d." not in lc and "median" not in lc):
            expected_col = c
        if expected_col is None and ("median expected" in lc):
            expected_col = c
        if observed_col is None and "observed" in lc:
            observed_col = c
        if one_plus is None and ("1 s.d. +" in lc or lc == "1 s.d. +"):
            one_plus = c
        if one_minus is None and ("1 s.d. -" in lc or lc == "1 s.d. -"):
            one_minus = c
        if two_plus is None and ("2 s.d. +" in lc or lc == "2 s.d. +"):
            two_plus = c
        if two_minus is None and ("2 s.d. -" in lc or lc == "2 s.d. -"):
            two_minus = c
    
    # NEW: If no expected/observed found but we have sigma columns, 
    # use first non-x numeric column as central value
    if expected_col is None and observed_col is None and (one_plus is not None or one_minus is not None):
        for c in df.columns:
            if c == x_col or c == "_x_mid":
                continue
            if str(c).lower() in ["1 s.d. +", "1 s.d. -", "2 s.d. +", "2 s.d. -"]:
                continue
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() >= 3:
                expected_col = c
                break

    # Pattern B (1 σ expected ... as absolute)
    one_sigma_abs = None
    two_sigma_abs = None
    for c in df.columns:
        lc = str(c).lower()
        if one_sigma_abs is None and ("1" in lc and ("sigma" in lc or "\\sigma" in lc) and "expected" in lc and "s.d." not in lc):
            one_sigma_abs = c
        if two_sigma_abs is None and ("2" in lc and ("sigma" in lc or "\\sigma" in lc) and "expected" in lc and "s.d." not in lc):
            two_sigma_abs = c

    # If expected missing but "expected cross section upper limit ..." exists
    if expected_col is None:
        expected_col = _find_first_col(df, [lambda s: "expected" in s, lambda s: "limit" in s or "upper limit" in s])

    # Choose main y
    y_main = expected_col or observed_col
    if y_main is None:
        # fallback: first numeric column after x
        for c in df.columns:
            if c == x_col or c == "_x_mid":
                continue
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() >= 3:
                y_main = c
                break

    if y_main is None:
        fig = go.Figure()
        fig.update_layout(title=title)
        return fig, PlotResult(figure_type=figure_type, x_col=x_col, y_cols_used=[])

    # Clean
    df[y_main] = _to_numeric_series(df, y_main)
    df = df.dropna(subset=[x_col, y_main]).sort_values(x_col)

    fig = go.Figure()

    used_cols = [str(y_main)]
    has_1sigma = False
    has_2sigma = False
    band_cols_dict: Dict[str, str] = {}

    # Band options
    if figure_type == "limit_1d_band":
        # Option A: expected + (1 s.d. +/-) are deltas
        if expected_col is not None and one_plus is not None and one_minus is not None:
            df[expected_col] = _to_numeric_series(df, expected_col)
            df[one_plus] = _to_numeric_series(df, one_plus)
            df[one_minus] = _to_numeric_series(df, one_minus)

            # ─────────────────────────────────────────────────────────────
            # INFER BAND MODE: Are plus/minus columns deltas or absolute?
            # ─────────────────────────────────────────────────────────────
            band_mode, mode_warnings = _infer_band_mode(df, expected_col, one_plus, one_minus)
            warnings.extend(mode_warnings)
            
            y = df[expected_col]
            
            if band_mode == BandMode.DELTA:
                # Columns are offsets from central value
                y_upper_1s = y + df[one_plus]
                y_lower_1s = y + df[one_minus]
            elif band_mode == BandMode.ABSOLUTE:
                # Columns are absolute y values
                y_upper_1s = df[one_plus]
                y_lower_1s = df[one_minus]
            else:
                # UNKNOWN: Don't draw bands, just lines with warning
                warnings.append("Band mode unknown - drawing lines only, no fill")
                fig.add_trace(go.Scatter(x=df[x_col], y=y, mode="lines+markers", name="Expected (median)"))
                fig.add_trace(go.Scatter(x=df[x_col], y=df[one_plus], mode="lines", name="1σ upper", line=dict(dash="dash")))
                fig.add_trace(go.Scatter(x=df[x_col], y=df[one_minus], mode="lines", name="1σ lower", line=dict(dash="dash")))
                used_cols += [str(one_plus), str(one_minus)]
                band_cols_dict = {"one_plus": str(one_plus), "one_minus": str(one_minus)}
                
                if observed_col is not None:
                    df[observed_col] = _to_numeric_series(df, observed_col)
                    fig.add_trace(go.Scatter(x=df[x_col], y=df[observed_col], mode="lines+markers", name="Observed"))
                    used_cols.append(str(observed_col))
                
                fig.update_layout(title=title, xaxis_title=x_axis_title, yaxis_title=y_label_override or str(y_main))
                if y_log:
                    fig.update_yaxes(type="log")
                return fig, PlotResult(
                    figure_type=figure_type, 
                    x_col=x_col, 
                    y_cols_used=used_cols,
                    band_mode=band_mode,
                    warnings=tuple(warnings),
                    has_1sigma=False,
                    has_2sigma=False,
                    band_cols=band_cols_dict,
                )
            
            # ─────────────────────────────────────────────────────────────
            # HEP STANDARD: Draw 2σ first (yellow), then 1σ (green), then median
            # ─────────────────────────────────────────────────────────────
            has_1sigma = True
            band_cols_dict["one_plus"] = str(one_plus)
            band_cols_dict["one_minus"] = str(one_minus)
            
            # Check for 2σ bands
            if two_plus is not None and two_minus is not None:
                df[two_plus] = _to_numeric_series(df, two_plus)
                df[two_minus] = _to_numeric_series(df, two_minus)
                
                if band_mode == BandMode.DELTA:
                    y_upper_2s = y + df[two_plus]
                    y_lower_2s = y + df[two_minus]
                else:  # ABSOLUTE
                    y_upper_2s = df[two_plus]
                    y_lower_2s = df[two_minus]
                
                has_2sigma = True
                band_cols_dict["two_plus"] = str(two_plus)
                band_cols_dict["two_minus"] = str(two_minus)
                used_cols += [str(two_plus), str(two_minus)]
                
                # Draw 2σ band (yellow/orange)
                fig.add_trace(go.Scatter(
                    x=df[x_col], y=y_lower_2s, mode="lines", line=dict(width=0), 
                    showlegend=False, hoverinfo="skip"
                ))
                fig.add_trace(go.Scatter(
                    x=df[x_col], y=y_upper_2s, mode="lines", fill="tonexty", 
                    name="Expected ±2σ", fillcolor="rgba(255, 200, 0, 0.3)",
                    line=dict(width=0)
                ))
            
            # Draw 1σ band (green)
            fig.add_trace(go.Scatter(
                x=df[x_col], y=y_lower_1s, mode="lines", line=dict(width=0), 
                showlegend=False, hoverinfo="skip"
            ))
            fig.add_trace(go.Scatter(
                x=df[x_col], y=y_upper_1s, mode="lines", fill="tonexty", 
                name="Expected ±1σ", fillcolor="rgba(0, 200, 0, 0.4)",
                line=dict(width=0)
            ))
            
            # Draw median expected (dashed black)
            fig.add_trace(go.Scatter(
                x=df[x_col], y=y, mode="lines", 
                name="Expected (median)", line=dict(color="black", dash="dash")
            ))

            used_cols += [str(one_plus), str(one_minus)]

            # Observed line (solid black with markers)
            if observed_col is not None:
                df[observed_col] = _to_numeric_series(df, observed_col)
                fig.add_trace(go.Scatter(
                    x=df[x_col], y=df[observed_col], mode="lines+markers", 
                    name="Observed", line=dict(color="black")
                ))
                used_cols.append(str(observed_col))

        # Option B: absolute 1σ expected exists (not delta) -> draw as separate lines (no fill)
        elif expected_col is not None and one_sigma_abs is not None:
            band_mode = BandMode.ABSOLUTE
            df[expected_col] = _to_numeric_series(df, expected_col)
            df[one_sigma_abs] = _to_numeric_series(df, one_sigma_abs)

            fig.add_trace(go.Scatter(x=df[x_col], y=df[expected_col], mode="lines+markers", name="Expected (median)"))
            fig.add_trace(go.Scatter(x=df[x_col], y=df[one_sigma_abs], mode="lines", name="Expected (1σ)"))
            used_cols += [str(one_sigma_abs)]

            if observed_col is not None:
                df[observed_col] = _to_numeric_series(df, observed_col)
                fig.add_trace(go.Scatter(x=df[x_col], y=df[observed_col], mode="lines+markers", name="Observed"))
                used_cols.append(str(observed_col))
        else:
            # fallback: just plot y_main
            warnings.append("No band columns found - plotting central value only")
            fig.add_trace(go.Scatter(x=df[x_col], y=df[y_main], mode="lines+markers", name=str(y_main)))

    else:
        # non-band: just lines
        fig.add_trace(go.Scatter(x=df[x_col], y=df[y_main], mode="lines+markers", name=str(y_main)))

        # If observed exists and different from y_main, plot it too
        if observed_col is not None and str(observed_col) != str(y_main):
            df[observed_col] = _to_numeric_series(df, observed_col)
            fig.add_trace(go.Scatter(x=df[x_col], y=df[observed_col], mode="lines+markers", name="Observed"))
            used_cols.append(str(observed_col))

    fig.update_layout(title=title, xaxis_title=x_axis_title, yaxis_title=y_label_override or str(y_main))
    if y_log:
        fig.update_yaxes(type="log")

    return fig, PlotResult(
        figure_type=figure_type, 
        x_col=x_col, 
        y_cols_used=used_cols,
        band_mode=band_mode,
        warnings=tuple(warnings),
        has_1sigma=has_1sigma,
        has_2sigma=has_2sigma,
        band_cols=band_cols_dict if band_cols_dict else None,
    )
