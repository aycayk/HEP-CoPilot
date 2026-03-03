import pytest
import pandas as pd
import sys
from unittest.mock import MagicMock

# Mock plotly before importing plot_factory
sys.modules['plotly'] = MagicMock()
sys.modules['plotly.graph_objects'] = MagicMock()

from utils.plot_factory import (
    BandMode,
    PlotResult, 
    _infer_band_mode,
    plot_from_bins_dataframe,
)


class TestBandModeInference:
    """Test _infer_band_mode function."""
    
    def test_delta_mode_positive_offsets(self):
        """Plus col values > 0 = DELTA mode."""
        df = pd.DataFrame({
            "expected": [10.0, 20.0, 30.0],
            "1 s.d. +": [1.0, 2.0, 3.0],   # Positive deltas
            "1 s.d. -": [-1.0, -2.0, -3.0],  # Negative deltas
        })
        mode, warnings = _infer_band_mode(df, "expected", "1 s.d. +", "1 s.d. -")
        assert mode == BandMode.DELTA
        assert len(warnings) == 0
    
    def test_absolute_mode_values_near_expected(self):
        """Plus col values close to expected = ABSOLUTE mode."""
        df = pd.DataFrame({
            "expected": [10.0, 20.0, 30.0],
            "upper band": [12.0, 24.0, 36.0],   # Absolute upper
            "lower band": [8.0, 16.0, 24.0],    # Absolute lower
        })
        mode, warnings = _infer_band_mode(df, "expected", "upper band", "lower band")
        assert mode == BandMode.ABSOLUTE
    
    def test_unknown_mode_ambiguous(self):
        """Ambiguous data → UNKNOWN (conservative)."""
        df = pd.DataFrame({
            "expected": [1.0, 2.0, 3.0],
            "plus": [0.5, 1.1, 0.8],  # Mix: some positive, some near expected
            "minus": [0.3, 0.9, 0.7],
        })
        mode, warnings = _infer_band_mode(df, "expected", "plus", "minus")
        # Should be UNKNOWN because ratio test is ambiguous
        assert mode == BandMode.UNKNOWN
    
    def test_absolute_hint_requires_ordering_check(self):
        """Even with 'upper band' hint, ordering must be verified."""
        # This has "upper band" hint BUT ordering is wrong (plus < central)
        df = pd.DataFrame({
            "expected": [10.0, 20.0, 30.0],
            "upper band": [5.0, 10.0, 15.0],   # WRONG: upper < central
            "lower band": [15.0, 25.0, 35.0],  # WRONG: lower > central
        })
        mode, warnings = _infer_band_mode(df, "expected", "upper band", "lower band")
        assert mode == BandMode.UNKNOWN
        assert any("ordering check failed" in w for w in warnings)


class TestTwoSigmaBands:
    """Test 2σ band detection and plotting."""
    
    def test_plot_result_has_2sigma_flag(self):
        """PlotResult reports has_2sigma when 2σ cols present."""
        df = pd.DataFrame({
            "mass": [100, 200, 300, 400, 500],
            "Expected Limit": [10.0, 8.0, 6.0, 5.0, 4.0],
            "Observed Limit": [11.0, 9.0, 7.0, 5.5, 4.2],
            "1 s.d. +": [2.0, 1.6, 1.2, 1.0, 0.8],
            "1 s.d. -": [-2.0, -1.6, -1.2, -1.0, -0.8],
            "2 s.d. +": [4.0, 3.2, 2.4, 2.0, 1.6],
            "2 s.d. -": [-4.0, -3.2, -2.4, -2.0, -1.6],
        })
        fig, result = plot_from_bins_dataframe(
            df, 
            figure_type="limit_1d_band", 
            title="Test 2σ bands"
        )
        
        assert result.has_1sigma is True
        assert result.has_2sigma is True
        assert "two_plus" in result.band_cols
        assert "two_minus" in result.band_cols
    
    def test_plot_result_only_1sigma(self):
        """PlotResult shows has_2sigma=False when only 1σ present."""
        df = pd.DataFrame({
            "mass": [100, 200, 300],
            "Expected Limit": [10.0, 8.0, 6.0],
            "1 s.d. +": [2.0, 1.6, 1.2],
            "1 s.d. -": [-2.0, -1.6, -1.2],
        })
        fig, result = plot_from_bins_dataframe(
            df, 
            figure_type="limit_1d_band", 
            title="Test 1σ only"
        )
        
        assert result.has_1sigma is True
        assert result.has_2sigma is False


class TestPlotResultSerialization:
    """Test PlotResult.to_dict() for citation chain."""
    
    def test_to_dict_includes_all_fields(self):
        """to_dict() includes all band metadata."""
        result = PlotResult(
            figure_type="limit_1d_band",
            x_col="mass",
            y_cols_used=["expected", "observed"],
            band_mode=BandMode.DELTA,
            warnings=("test warning",),
            has_1sigma=True,
            has_2sigma=True,
            band_cols={"one_plus": "1 s.d. +", "two_minus": "2 s.d. -"},
        )
        d = result.to_dict()
        
        assert d["figure_type"] == "limit_1d_band"
        assert d["band_mode"] == "delta"
        assert d["has_1sigma"] is True
        assert d["has_2sigma"] is True
        assert d["band_cols"]["one_plus"] == "1 s.d. +"
        assert d["warnings"] == ["test warning"]


class TestBandHintPatterns:
    """Test that band hint patterns are specific enough."""
    
    def test_generic_upper_not_triggering_absolute(self):
        """Plain 'upper' in column name shouldn't trigger absolute mode."""
        df = pd.DataFrame({
            "expected": [10.0, 20.0, 30.0],
            "upper": [1.0, 2.0, 3.0],   # Generic name, positive values = deltas
            "lower": [-1.0, -2.0, -3.0],
        })
        mode, warnings = _infer_band_mode(df, "expected", "upper", "lower")
        # Should NOT be ABSOLUTE just because column is named "upper"
        assert mode == BandMode.DELTA
    
    def test_upper_band_triggers_absolute_check(self):
        """'upper band' pattern should trigger absolute check."""
        df = pd.DataFrame({
            "expected": [10.0, 20.0, 30.0],
            "upper band": [12.0, 24.0, 36.0],   # Compound pattern + absolute values
            "lower band": [8.0, 16.0, 24.0],
        })
        mode, warnings = _infer_band_mode(df, "expected", "upper band", "lower band")
        assert mode == BandMode.ABSOLUTE

class TestLabelOverrides:
    """Test standard axis label overrides."""
    
    def test_overrides_applied(self):
        """Overrides replace raw column names."""
        df = pd.DataFrame({
            "_x_mid": [100, 200, 300],
            "Cross Section": [10.0, 5.0, 2.0],
        })
        fig, res = plot_from_bins_dataframe(
            df, 
            figure_type="limit_1d_lines", 
            title="Override Test",
            x_label_override="Gluino Mass [GeV]",
            y_label_override="XS [pb]",
        )
        
        # Since fig is a Mock, we check the update_layout call arguments
        # fig.update_layout(title="...", xaxis_title="...", ...)
        call_kwargs = fig.update_layout.call_args[1]
        assert call_kwargs['xaxis_title'] == "Gluino Mass [GeV]"
        assert call_kwargs['yaxis_title'] == "XS [pb]"

    def test_default_labels(self):
        """Defaults fallback to x_col and y_main."""
        df = pd.DataFrame({
            "_x_mid": [100, 200, 300],
            "val": [1, 2, 3]
        })
        fig, res = plot_from_bins_dataframe(
            df,
            figure_type="limit_1d_lines",
            title="Default Test"
        )
        
        call_kwargs = fig.update_layout.call_args[1]
        assert call_kwargs['xaxis_title'] == "_x_mid"
        assert call_kwargs['yaxis_title'] == "val"
