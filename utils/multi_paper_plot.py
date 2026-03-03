# utils/multi_paper_plot.py
"""
Multi-paper comparison plotting utilities.

This module enables plotting limits/exclusions from multiple papers
on the same axes for cross-experiment comparison (e.g., CMS vs ATLAS).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.logger import setup_logger

logger = setup_logger(__name__)


# Color schemes for different experiments
EXPERIMENT_COLORS = {
    "CMS": {"observed": "#1f77b4", "expected": "#aec7e8", "band": "rgba(31,119,180,0.2)"},
    "ATLAS": {"observed": "#ff7f0e", "expected": "#ffbb78", "band": "rgba(255,127,14,0.2)"},
    "LHCb": {"observed": "#2ca02c", "expected": "#98df8a", "band": "rgba(44,160,44,0.2)"},
    "UNKNOWN": {"observed": "#7f7f7f", "expected": "#c7c7c7", "band": "rgba(127,127,127,0.2)"},
}

# Line styles for different papers within same experiment
LINE_STYLES = ["solid", "dash", "dot", "dashdot"]


@dataclass
class PaperLimitData:
    """Data from a single paper for comparison plotting."""
    paper_id: int
    paper_title: str
    experiment: str
    figure_id: int
    figure_label: str
    x_values: List[float]
    y_observed: List[float]
    y_expected: Optional[List[float]] = None
    y_1sigma_up: Optional[List[float]] = None
    y_1sigma_down: Optional[List[float]] = None
    y_2sigma_up: Optional[List[float]] = None
    y_2sigma_down: Optional[List[float]] = None
    x_label: str = "Mass [GeV]"
    y_label: str = "Cross section [fb]"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "experiment": self.experiment,
            "figure_id": self.figure_id,
            "figure_label": self.figure_label,
            "x_range": [min(self.x_values), max(self.x_values)] if self.x_values else None,
            "y_range": [min(self.y_observed), max(self.y_observed)] if self.y_observed else None,
            "has_expected": self.y_expected is not None,
            "has_1sigma": self.y_1sigma_up is not None,
            "has_2sigma": self.y_2sigma_up is not None,
        }


@dataclass
class MultiPaperPlotResult:
    """Result of multi-paper comparison plot."""
    plot_path: str
    papers_included: List[Dict[str, Any]]
    x_overlap_range: Optional[Tuple[float, float]] = None
    comparison_notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "plot_path": self.plot_path,
            "papers_included": self.papers_included,
            "x_overlap_range": list(self.x_overlap_range) if self.x_overlap_range else None,
            "comparison_notes": self.comparison_notes,
            "warnings": self.warnings,
        }


class MultiPaperPlotter:
    """
    Creates comparison plots from multiple papers/experiments.
    
    Enables side-by-side visualization of exclusion limits from
    different experiments or analyses on the same observable.
    """
    
    def __init__(self, output_dir: str = "outputs/plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_limit_comparison(
        self,
        paper_data: List[PaperLimitData],
        title: str = "Cross-Experiment Limit Comparison",
        show_bands: bool = True,
        log_y: bool = True,
    ) -> MultiPaperPlotResult:
        """
        Create a comparison plot of limits from multiple papers.
        
        Args:
            paper_data: List of PaperLimitData from different papers
            title: Plot title
            show_bands: Whether to show uncertainty bands
            log_y: Whether to use log scale for y-axis
            
        Returns:
            MultiPaperPlotResult with plot path and metadata
        """
        if not paper_data:
            return MultiPaperPlotResult(
                plot_path="",
                papers_included=[],
                warnings=["No data provided for comparison plot"],
            )
        
        fig = go.Figure()
        papers_included = []
        comparison_notes = []
        warnings = []
        
        # Track x ranges for overlap calculation
        all_x_mins = []
        all_x_maxs = []
        
        # Group by experiment for color assignment
        experiment_counts = {}
        
        for i, data in enumerate(paper_data):
            exp = data.experiment
            if exp not in experiment_counts:
                experiment_counts[exp] = 0
            paper_idx = experiment_counts[exp]
            experiment_counts[exp] += 1
            
            colors = EXPERIMENT_COLORS.get(exp, EXPERIMENT_COLORS["UNKNOWN"])
            line_style = LINE_STYLES[paper_idx % len(LINE_STYLES)]
            
            # Track x range
            if data.x_values:
                all_x_mins.append(min(data.x_values))
                all_x_maxs.append(max(data.x_values))
            
            # Short label for legend
            short_title = data.paper_title[:30] + "..." if len(data.paper_title) > 30 else data.paper_title
            legend_name = f"{exp} - {short_title}"
            
            # Add 2σ band (if available and show_bands)
            if show_bands and data.y_2sigma_up and data.y_2sigma_down:
                fig.add_trace(go.Scatter(
                    x=data.x_values + data.x_values[::-1],
                    y=data.y_2sigma_up + data.y_2sigma_down[::-1],
                    fill="toself",
                    fillcolor=colors["band"].replace("0.2", "0.1"),
                    line=dict(width=0),
                    name=f"{exp} ±2σ",
                    legendgroup=f"{exp}_{i}",
                    showlegend=False,
                    hoverinfo="skip",
                ))
            
            # Add 1σ band (if available and show_bands)
            if show_bands and data.y_1sigma_up and data.y_1sigma_down:
                fig.add_trace(go.Scatter(
                    x=data.x_values + data.x_values[::-1],
                    y=data.y_1sigma_up + data.y_1sigma_down[::-1],
                    fill="toself",
                    fillcolor=colors["band"],
                    line=dict(width=0),
                    name=f"{exp} ±1σ",
                    legendgroup=f"{exp}_{i}",
                    showlegend=False,
                    hoverinfo="skip",
                ))
            
            # Add expected limit (dashed)
            if data.y_expected:
                fig.add_trace(go.Scatter(
                    x=data.x_values,
                    y=data.y_expected,
                    mode="lines",
                    line=dict(color=colors["expected"], width=2, dash="dash"),
                    name=f"{legend_name} (expected)",
                    legendgroup=f"{exp}_{i}",
                    showlegend=True,
                    hovertemplate=f"<b>{exp}</b><br>Mass: %{{x}} GeV<br>Expected: %{{y:.3g}}<extra></extra>",
                ))
            
            # Add observed limit (solid)
            fig.add_trace(go.Scatter(
                x=data.x_values,
                y=data.y_observed,
                mode="lines+markers",
                line=dict(color=colors["observed"], width=2, dash=line_style),
                marker=dict(size=4),
                name=f"{legend_name} (observed)",
                legendgroup=f"{exp}_{i}",
                showlegend=True,
                hovertemplate=f"<b>{exp}</b><br>Mass: %{{x}} GeV<br>Observed: %{{y:.3g}}<extra></extra>",
            ))
            
            papers_included.append(data.to_dict())
        
        # Calculate overlap range
        x_overlap_range = None
        if all_x_mins and all_x_maxs:
            overlap_min = max(all_x_mins)
            overlap_max = min(all_x_maxs)
            if overlap_min < overlap_max:
                x_overlap_range = (overlap_min, overlap_max)
                comparison_notes.append(
                    f"X-axis overlap region: {overlap_min:.0f} - {overlap_max:.0f} {paper_data[0].x_label.split('[')[-1].replace(']','')}"
                )
            else:
                warnings.append("No overlapping x-range between papers")
        
        # Layout
        fig.update_layout(
            title=dict(text=title, x=0.5, xanchor="center"),
            xaxis_title=paper_data[0].x_label if paper_data else "X",
            yaxis_title=paper_data[0].y_label if paper_data else "Y",
            yaxis_type="log" if log_y else "linear",
            hovermode="x unified",
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.02,
                bgcolor="rgba(255,255,255,0.8)",
            ),
            template="plotly_white",
            width=1000,
            height=600,
        )
        
        # Add annotation for overlap region
        if x_overlap_range:
            fig.add_vrect(
                x0=x_overlap_range[0],
                x1=x_overlap_range[1],
                fillcolor="rgba(0,255,0,0.05)",
                line_width=0,
                annotation_text="Overlap Region",
                annotation_position="top left",
            )
        
        # Generate filename
        hash_str = hashlib.md5(
            "_".join([str(d.figure_id) for d in paper_data]).encode()
        ).hexdigest()[:8]
        filename = f"comparison_{hash_str}.html"
        plot_path = os.path.join(self.output_dir, filename)
        
        fig.write_html(plot_path, include_plotlyjs="cdn")
        logger.info(f"Multi-paper comparison plot saved: {plot_path}")
        
        return MultiPaperPlotResult(
            plot_path=plot_path,
            papers_included=papers_included,
            x_overlap_range=x_overlap_range,
            comparison_notes=comparison_notes,
            warnings=warnings,
        )
    
    def plot_consistency_check(
        self,
        paper_data: List[PaperLimitData],
        x_point: float,
        title: str = "Cross-Experiment Consistency Check",
    ) -> Dict[str, Any]:
        """
        Compare limit values at a specific x-point across papers.
        
        Args:
            paper_data: List of PaperLimitData
            x_point: The x value to compare at
            title: Plot title
            
        Returns:
            Dictionary with comparison results and consistency assessment
        """
        results = {
            "x_point": x_point,
            "papers": [],
            "consistency": "unknown",
            "max_difference_percent": None,
            "notes": [],
        }
        
        values_at_x = []
        
        for data in paper_data:
            # Interpolate to find value at x_point
            if not data.x_values or not data.y_observed:
                continue
                
            x_arr = data.x_values
            y_arr = data.y_observed
            
            # Simple linear interpolation
            if x_point < min(x_arr) or x_point > max(x_arr):
                results["notes"].append(
                    f"{data.experiment} ({data.paper_title[:20]}): x={x_point} out of range [{min(x_arr):.0f}, {max(x_arr):.0f}]"
                )
                continue
            
            # Find bracketing indices
            for j in range(len(x_arr) - 1):
                if x_arr[j] <= x_point <= x_arr[j + 1]:
                    # Linear interpolation
                    frac = (x_point - x_arr[j]) / (x_arr[j + 1] - x_arr[j])
                    y_interp = y_arr[j] + frac * (y_arr[j + 1] - y_arr[j])
                    
                    paper_result = {
                        "experiment": data.experiment,
                        "paper_title": data.paper_title[:30],
                        "figure_id": data.figure_id,
                        "value_at_x": y_interp,
                    }
                    results["papers"].append(paper_result)
                    values_at_x.append((data.experiment, y_interp))
                    break
        
        # Assess consistency
        if len(values_at_x) >= 2:
            vals = [v[1] for v in values_at_x]
            mean_val = sum(vals) / len(vals)
            max_diff = max(vals) - min(vals)
            
            if mean_val > 0:
                max_diff_pct = (max_diff / mean_val) * 100
                results["max_difference_percent"] = max_diff_pct
                
                if max_diff_pct < 20:
                    results["consistency"] = "good"
                    results["notes"].append(f"Results are consistent within 20% at x={x_point}")
                elif max_diff_pct < 50:
                    results["consistency"] = "moderate"
                    results["notes"].append(f"Moderate tension ({max_diff_pct:.1f}% difference) at x={x_point}")
                else:
                    results["consistency"] = "poor"
                    results["notes"].append(f"Significant discrepancy ({max_diff_pct:.1f}% difference) at x={x_point}")
        
        return results


def extract_limit_data_from_figure(
    db_manager,
    figure_id: int,
) -> Optional[PaperLimitData]:
    """
    Extract PaperLimitData from a database figure record.
    
    Args:
        db_manager: Database manager instance
        figure_id: Figure ID to extract from
        
    Returns:
        PaperLimitData or None if extraction fails
    """
    try:
        # Get figure info
        with db_manager.get_cursor() as cur:
            cur.execute("""
                SELECT f.figure_id, f.paper_id, f.figure_number, f.caption, f.label,
                       f.observable, f.y_variables, f.qualifiers, f.metadata,
                       p.title, p.experiment, p.collaboration
                FROM hep_figures f
                JOIN papers p ON f.paper_id = p.paper_id
                WHERE f.figure_id = %s
            """, (figure_id,))
            row = cur.fetchone()
            
            if not row:
                return None
            
            fig_id = row['figure_id']
            paper_id = row['paper_id']
            fig_num = row['figure_number']
            caption = row['caption']
            label = row['label']
            observable = row['observable']
            y_vars = row['y_variables']
            qualifiers = row['qualifiers']
            metadata = row['metadata']
            paper_title = row['title']
            experiment = row['experiment']
            collaboration = row['collaboration']
            
        # Get bin data - filter for "observed" series which contains the main limit values
        with db_manager.get_cursor() as cur:
            # First check what series are available
            cur.execute("""
                SELECT DISTINCT bin_data->>'series' as series 
                FROM hep_bins 
                WHERE figure_id = %s
            """, (figure_id,))
            series_rows = cur.fetchall()
            available_series = [r['series'] for r in series_rows if r['series']]
            
            # Prioritize observed limits, then expected, then first available
            target_series = None
            for s in available_series:
                s_lower = s.lower()
                if 'observed' in s_lower and ('limit' in s_lower or 'upper' in s_lower):
                    target_series = s
                    break
            
            if not target_series:
                for s in available_series:
                    s_lower = s.lower()
                    if 'expected' in s_lower and ('limit' in s_lower or 'upper' in s_lower):
                        target_series = s
                        break
            
            if not target_series and available_series:
                # Just take first non-error series
                for s in available_series:
                    s_lower = s.lower()
                    if 's.d.' not in s_lower and 'sigma' not in s_lower:
                        target_series = s
                        break
            
            if not target_series and available_series:
                target_series = available_series[0]
            
            # Now get the actual data
            cur.execute("""
                SELECT x_low, x_high, x_mid, y_value, y_error, bin_data
                FROM hep_bins
                WHERE figure_id = %s 
                  AND (bin_data->>'series' = %s OR %s IS NULL)
                ORDER BY COALESCE(x_mid, x_low)
            """, (figure_id, target_series, target_series))
            bins = cur.fetchall()
            
            if not bins:
                logger.warning(f"No bin data for figure {figure_id}")
                return None
            
            # Extract values - use x_mid if available, otherwise calculate from x_low/x_high
            x_values = []
            y_observed = []
            
            for b in bins:
                # Get x value
                if b['x_mid'] is not None:
                    x_values.append(float(b['x_mid']))
                elif b['x_low'] is not None and b['x_high'] is not None:
                    x_values.append((float(b['x_low']) + float(b['x_high'])) / 2)
                else:
                    continue  # Skip rows without x data
                
                # Get y value
                if b['y_value'] is not None:
                    y_observed.append(float(b['y_value']))
                else:
                    y_observed.append(0.0)
            
            if not x_values or len(x_values) < 2:
                logger.warning(f"Insufficient data points for figure {figure_id}")
                return None
            
            # Initialize band data
            y_1sigma_up = None
            y_1sigma_down = None
            y_2sigma_up = None
            y_2sigma_down = None
            
            # Determine axis labels from observable/qualifiers
            x_label = "Mass [GeV]"
            y_label = "Cross section [fb]"
            
            if observable:
                if "limit" in observable.lower():
                    y_label = "95% CL Upper Limit [fb]"
            
            return PaperLimitData(
                paper_id=paper_id,
                paper_title=paper_title or "Unknown",
                experiment=experiment or "UNKNOWN",
                figure_id=fig_id,
                figure_label=label or fig_num or f"Figure {fig_id}",
                x_values=x_values,
                y_observed=y_observed,
                y_expected=None,  # Would need separate expected column
                y_1sigma_up=y_1sigma_up,
                y_1sigma_down=y_1sigma_down,
                y_2sigma_up=y_2sigma_up,
                y_2sigma_down=y_2sigma_down,
                x_label=x_label,
                y_label=y_label,
                metadata=metadata or {},
            )
                
    except Exception as e:
        logger.error(f"Failed to extract limit data from figure {figure_id}: {e}")
        return None


def find_comparable_figures(
    db_manager,
    observable: str,
    min_papers: int = 2,
) -> List[Tuple[int, str, str]]:
    """
    Find figures from different papers that measure the same observable.
    
    Args:
        db_manager: Database manager instance
        observable: Observable type to match (e.g., 'limit_1d', 'cross_section')
        min_papers: Minimum number of different papers required
        
    Returns:
        List of (figure_id, paper_title, experiment) tuples
    """
    try:
        with db_manager.get_cursor() as cur:
            cur.execute("""
                SELECT f.figure_id, p.title, p.experiment, f.observable, f.caption
                FROM hep_figures f
                JOIN papers p ON f.paper_id = p.paper_id
                WHERE f.observable ILIKE %s OR f.caption ILIKE %s
                ORDER BY p.experiment, f.figure_id
            """, (f"%{observable}%", f"%{observable}%"))
            
            results = cur.fetchall()
            
            # Check if we have enough papers
            paper_ids = set()
            for row in results:
                paper_ids.add(row['title'])  # title as identifier
            
            if len(paper_ids) >= min_papers:
                return [(r['figure_id'], r['title'], r['experiment']) for r in results]
            
            return []
                
    except Exception as e:
        logger.error(f"Failed to find comparable figures: {e}")
        return []
