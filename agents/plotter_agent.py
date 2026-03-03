"""
Plotter Agent for HEP-CoPilot
=============================

Responsible for "Smart Plotting" and visual synthesis:
1. Validates that multiple datasets can be plotted on the same axes.
2. Aligns units and ranges.
3. Identifies "open windows" (parameter space not excluded).
4. Detects tension (overlapping exclusions).
5. Generates the visual plot (standardized matplotlib).
"""

from typing import List, Dict, Any, Optional, Tuple, Literal
import matplotlib.pyplot as plt
import numpy as np
import io
import os
from dataclasses import dataclass
from utils.logger import logger
from utils.physics_units import PhysicsUnitUtils

@dataclass
class PlotSeries:
    """A single data series (e.g., one limit curve) for plotting."""
    name: str # e.g. "CMS-SUS-20-001 Obs"
    x_values: List[float]
    y_values: List[float] # limit or value
    x_unit: str
    y_unit: str
    x_quantity: str # e.g. "mass_stop", "mass_gluino"
    y_quantity: str # e.g. "cross_section", "limit_95cl"
    series_type: Literal['exclusion', 'observed', 'expected', 'theory']
    color: Optional[str] = None
    
    # Error bands (optional)
    errors_are_absolute: bool = True # If False, errors are deltas relative to y_values
    y_error_plus_1: Optional[List[float]] = None
    y_error_minus_1: Optional[List[float]] = None
    y_error_plus_2: Optional[List[float]] = None
    y_error_minus_2: Optional[List[float]] = None

@dataclass
class PlotSynthesisResult:
    """Result of the plotting attempt."""
    success: bool
    plot_path: Optional[str]
    plot_base64: Optional[str]
    messages: List[str]
    overlap_regions: List[Dict[str, Any]] # e.g. [{"range": [400, 500], "status": "excluded_by_both"}]
    tension_regions: List[Dict[str, Any]] # e.g. [{"range": [600, 700], "status": "tension", "max_sigma": 2.1}]

class PlotterAgent:
    """
    The Visualizer Agent.
    
    Does NOT use LLMs. Uses strict logic to ensure scientific correctness.
    """
    
    def __init__(self, output_dir: str = "outputs/plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def check_compatibility(self, series_list: List[PlotSeries]) -> Tuple[bool, List[str]]:
        """
        Verify if series can be plotted together.
        Checks:
        1. X-axis unit AND quantity compatibility.
        2. Y-axis unit AND quantity compatibility.
        """
        if not series_list:
            return False, ["No data provided."]
            
        msgs = []
        base = series_list[0]
        
        for i, s in enumerate(series_list[1:], 1):
            # Unit checks
            if not PhysicsUnitUtils.are_compatible(base.x_unit, s.x_unit):
                msg = f"Incompatible X units: '{base.x_unit}' vs '{s.x_unit}' (Series {i})"
                msgs.append(msg)
                return False, msgs
            if not PhysicsUnitUtils.are_compatible(base.y_unit, s.y_unit):
                msg = f"Incompatible Y units: '{base.y_unit}' vs '{s.y_unit}' (Series {i})"
                msgs.append(msg)
                return False, msgs

            # Quantity checks (Strict)
            # Normalize strings usually managed by ReasoningAgent, but simple equality here
            if base.x_quantity != s.x_quantity:
                msg = f"Incompatible X quantities: '{base.x_quantity}' vs '{s.x_quantity}' (Series {i})"
                msgs.append(msg)
                return False, msgs
            if base.y_quantity != s.y_quantity:
                msg = f"Incompatible Y quantities: '{base.y_quantity}' vs '{s.y_quantity}' (Series {i})"
                msgs.append(msg)
                return False, msgs
                
        return True, ["Units and quantities compatible."]

    def synthesize_plot(
        self, 
        series_list: List[PlotSeries], 
        title: str, 
        x_label: str, 
        y_label: str
    ) -> PlotSynthesisResult:
        """
        Create a combined plot from multiple series.
        
        1. Normalize all series to base units.
        2. Interpolate share domains for analysis (gaps/tension).
        3. Draw plot.
        """
        logger.info(f"PlotterAgent synthesizing {len(series_list)} series for '{title}'")
        
        # 1. Compatibility Check
        is_compatible, msgs = self.check_compatibility(series_list)
        if not is_compatible:
            logger.warning(f"Plotting aborted: {msgs}")
            return PlotSynthesisResult(
                success=False, plot_path=None, plot_base64=None, 
                messages=msgs, overlap_regions=[], tension_regions=[]
            )
            
        # 2. Normalization
        # Use first series as reference unit (assume base from check_compatibility)
        ref_x_unit = PhysicsUnitUtils.normalize_value(0, series_list[0].x_unit, 'energy')[1] # prefer GeV
        ref_y_unit = PhysicsUnitUtils.normalize_value(0, series_list[0].y_unit, 'xsec')[1]   # prefer pb
        
        normalized_series = []
        for s in series_list:
            # Normalize X (energy)
            nx, _ = PhysicsUnitUtils.normalize_series(s.x_values, s.x_unit, 'energy')
            # Normalize Y (xsec)
            ny, _ = PhysicsUnitUtils.normalize_series(s.y_values, s.y_unit, 'xsec')
            
            # Normalize Error Bands (if present)
            nep1, nem1, nep2, nem2 = None, None, None, None
            if s.y_error_plus_1:
                nep1, _ = PhysicsUnitUtils.normalize_series(s.y_error_plus_1, s.y_unit, 'xsec')
            if s.y_error_minus_1:
                nem1, _ = PhysicsUnitUtils.normalize_series(s.y_error_minus_1, s.y_unit, 'xsec')
            if s.y_error_plus_2:
                nep2, _ = PhysicsUnitUtils.normalize_series(s.y_error_plus_2, s.y_unit, 'xsec')
            if s.y_error_minus_2:
                nem2, _ = PhysicsUnitUtils.normalize_series(s.y_error_minus_2, s.y_unit, 'xsec')

            ns = PlotSeries(
                name=s.name, x_values=nx, y_values=ny, 
                x_unit=ref_x_unit, y_unit=ref_y_unit,
                x_quantity=s.x_quantity, y_quantity=s.y_quantity,
                series_type=s.series_type, color=s.color,
                errors_are_absolute=s.errors_are_absolute,
                y_error_plus_1=nep1, y_error_minus_1=nem1,
                y_error_plus_2=nep2, y_error_minus_2=nem2
            )
            normalized_series.append(ns)
            
        # 3. Analysis (Gap/Tension) via Interpolation
        overlap_info, tension_info = self._analyze_overlaps(normalized_series)
        
        # 4. Rendering
        try:
            fig, ax = plt.subplots(figsize=(10, 7))
            
            # Step 4a: Plot lines first to establish autoscale limits
            for s in normalized_series:
                label = f"{s.name} ({s.series_type})"
                line_style = '-' if s.series_type in ['exclusion', 'observed'] else '--'
                # Main line
                ax.plot(s.x_values, s.y_values, label=label, linewidth=2, linestyle=line_style, zorder=3)

            ax.set_yscale('log')
            ax.autoscale(enable=True, axis='y')
            # Get limits derived from lines
            y_min, y_max = ax.get_ylim()
            # Ensure top is high enough for log plots if autoscale was tight
            # heuristics: if observed limit, usually we want to see a bit above
            fill_ceiling = y_max 
            
            # Step 4b: Draw Bands & Fills (zorder < 3)
            for s in normalized_series:
                # Handle Errors: Convert Delta -> Absolute if needed
                if s.y_error_plus_1 and s.y_error_minus_1:
                    if s.errors_are_absolute:
                        u1, l1 = s.y_error_plus_1, s.y_error_minus_1
                    else:
                        u1 = [v + e for v, e in zip(s.y_values, s.y_error_plus_1)]
                        l1 = [v - e for v, e in zip(s.y_values, s.y_error_minus_1)]
                    
                    ax.fill_between(s.x_values, l1, u1, color='gold', alpha=0.3, label=f"{s.name} ±1σ", zorder=2)
                    
                    if s.y_error_plus_2 and s.y_error_minus_2:
                        if s.errors_are_absolute:
                            u2, l2 = s.y_error_plus_2, s.y_error_minus_2
                        else:
                            u2 = [v + e for v, e in zip(s.y_values, s.y_error_plus_2)]
                            l2 = [v - e for v, e in zip(s.y_values, s.y_error_minus_2)]
                        ax.fill_between(s.x_values, l2, u2, color='yellow', alpha=0.15, label=f"{s.name} ±2σ", zorder=1)

                # Exclusion fill
                if s.series_type == 'exclusion':
                    # Fill from curve to derived ceiling
                    ax.fill_between(s.x_values, s.y_values, fill_ceiling, alpha=0.2, color=s.color, zorder=1)

            ax.set_title(title + f"\n(Normalized to {ref_x_unit}, {ref_y_unit})")
            ax.set_xlabel(f"{x_label} / {s.x_quantity} [{ref_x_unit}]")
            ax.set_ylabel(f"{y_label} / {s.y_quantity} [{ref_y_unit}]")
            
            ax.grid(True, which="both", ls="-", alpha=0.4)
            # Re-legend to capture bands if labeled
            # Deduplicate labels
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys())
            
            
            # Save
            filename = f"plot_synthesis_{abs(hash(title))}.png"
            path = os.path.join(self.output_dir, filename)
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            
            res = PlotSynthesisResult(
                success=True,
                plot_path=path,
                plot_base64=None,
                messages=["Plot generated successfully.", f"Units normalized to {ref_x_unit}/{ref_y_unit}"],
                overlap_regions=overlap_info,
                tension_regions=tension_info 
            )

            # [POLISH] Add scientific summary messages
            for o in overlap_info:
                 msg = f"Overlap observed in [{o['range'][0]:.1f}, {o['range'][1]:.1f}] {ref_x_unit}."
                 res.messages.append(msg)
            
            for t in tension_info:
                 msg = f"Tension observed in [{t['range'][0]:.1f}, {t['range'][1]:.1f}] {ref_x_unit} (Max Log Ratio: {t.get('max_log_ratio', 0):.2f})."
                 res.messages.append(msg)
            
            return res
            
        except Exception as e:
            logger.error(f"Plotting failed: {e}")
            return PlotSynthesisResult(
                success=False, plot_path=None, plot_base64=None,
                messages=[f"Plotting error: {str(e)}"], overlap_regions=[], tension_regions=[]
            )

    def _analyze_overlaps(self, series_list: List[PlotSeries]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Analyze overlaps using interpolation.
        Returns (overlap_regions, tension_regions).
        """
        overlaps = []
        tensions = []
        
        if len(series_list) < 2:
            return [], []
            
        # Get common intersection domain (not union) to avoid extrapolation
        start_points = [min(s.x_values) for s in series_list if s.x_values]
        end_points = [max(s.x_values) for s in series_list if s.x_values]
        
        if not start_points or not end_points:
             return [], []

        common_min = max(start_points) # Highest start
        common_max = min(end_points)   # Lowest end
        
        if common_min >= common_max:
             # No overlap in X
             return [], []
             
        # Create fine grid in common domain
        grid_x = np.linspace(common_min, common_max, 100)
        
        # Interpolate all series to this grid
        interpolated = []
        for s in series_list:
            # Sort X for interp
            sorted_pairs = sorted(zip(s.x_values, s.y_values))
            sx = [p[0] for p in sorted_pairs]
            sy = [p[1] for p in sorted_pairs]
            
            grid_y = np.interp(grid_x, sx, sy, left=np.nan, right=np.nan)
            interpolated.append({'y': grid_y, 'type': s.series_type, 'name': s.name})
            
        # Compare (Index 0 vs Index 1 for now - pair comparison)
        s1 = interpolated[0]
        s2 = interpolated[1]
        
        # Calculate diffs
        mask = (~np.isnan(s1['y'])) & (~np.isnan(s2['y'])) & (s1['y'] > 0) & (s2['y'] > 0)
        valid_indices = np.where(mask)[0]
        
        if len(valid_indices) == 0:
            return [], []
            
        # Define overlap region (where both exist)
        overlap_start = grid_x[valid_indices[0]]
        overlap_end = grid_x[valid_indices[-1]]
        overlaps.append({
            "range": [float(overlap_start), float(overlap_end)],
            "status": "intersection"
        })
        
        # Tension check: log10 ratio
        # log_ratio = |log10(s1) - log10(s2)|
        log_s1 = np.log10(s1['y'])
        log_s2 = np.log10(s2['y'])
        log_diff = np.abs(log_s1 - log_s2)
        
        # Threshold: e.g. 0.3 (approx factor of 2) or 1.0 (order of magnitude)
        # User requested tension metric report, let's find high tension regions > 0.5 (factor 3)
        high_tension_indices = np.where((mask) & (log_diff > 0.5))[0]
        
        if len(high_tension_indices) > 0:
             t_start = grid_x[high_tension_indices[0]]
             t_end = grid_x[high_tension_indices[-1]]
             tensions.append({
                 "range": [float(t_start), float(t_end)],
                 "status": "tension", 
                 "max_log_ratio": float(np.max(log_diff[high_tension_indices]))
             })
             
        return overlaps, tensions
