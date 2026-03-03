# tests/test_extraction_output.py
"""Tests for standardized extraction output."""

import pytest
import pandas as pd

from graph.agent_nodes import _extract_values_from_dataframe
from utils.plot_factory import PlotResult, BandMode


class TestExtractionOutputFormat:
    """Test extraction output has citation chain metadata."""
    
    def test_extraction_includes_x_col_used(self):
        """Extraction output should include x_col_used."""
        df = pd.DataFrame({
            "mass": [100, 200, 300, 400, 500],
            "limit": [1.0, 0.8, 0.6, 0.5, 0.4],
        })
        plot_result = PlotResult(
            figure_type="limit_1d",
            x_col="mass",
            y_cols_used=["limit"],
        )
        # Use target_params format matching function signature
        target_params = [{"x": 250}]
        
        result = _extract_values_from_dataframe(df, target_params, plot_result=plot_result)
        
        assert result["x_col_used"] == "mass"
    
    def test_extraction_includes_y_columns(self):
        """Extraction output should include selected_y_columns."""
        df = pd.DataFrame({
            "mass": [100, 200, 300],
            "expected": [1.0, 0.8, 0.6],
            "observed": [1.1, 0.9, 0.7],
        })
        plot_result = PlotResult(
            figure_type="limit_1d_band",
            x_col="mass",
            y_cols_used=["expected", "observed"],
        )
        target_params = [{"x": 200}]
        
        result = _extract_values_from_dataframe(df, target_params, plot_result=plot_result)
        
        assert result["selected_y_columns"] == ["expected", "observed"]
    
    def test_extraction_includes_plot_result(self):
        """Extraction output should include serialized PlotResult."""
        df = pd.DataFrame({
            "mass": [100, 200, 300],
            "limit": [1.0, 0.8, 0.6],
        })
        plot_result = PlotResult(
            figure_type="limit_1d_band",
            x_col="mass",
            y_cols_used=["limit"],
            band_mode=BandMode.DELTA,
            has_1sigma=True,
            has_2sigma=False,
        )
        target_params = [{"x": 200}]
        
        result = _extract_values_from_dataframe(df, target_params, plot_result=plot_result)
        
        assert result["plot_result"] is not None
        assert result["plot_result"]["band_mode"] == "delta"
        assert result["plot_result"]["has_1sigma"] is True
    
    def test_extraction_error_includes_metadata(self):
        """Even error results should include metadata fields."""
        df = pd.DataFrame({
            "mass": [100, 200, 300],
            "limit": [1.0, 0.8, 0.6],
        })
        plot_result = PlotResult(
            figure_type="limit_1d",
            x_col="nonexistent",  # Wrong column
            y_cols_used=["limit"],
        )
        target_params = [{"x": 200}]
        
        result = _extract_values_from_dataframe(df, target_params, plot_result=plot_result)
        
        assert result["status"] == "error"
        assert "x_col_used" in result
        assert "selected_y_columns" in result
