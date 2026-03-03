# tests/test_physics_intent.py
"""
Tests for the physics-aware intent parsing system.

These tests verify that the PhysicsIntent parser correctly extracts:
- Observable type (limit, efficiency, exclusion)
- Dimensionality (1D vs 2D)
- Target parameters (mass, lifetime, etc.)
- Evidence requirements (figure, table, text)
"""

import pytest
from utils.physics_intent import (
    parse_physics_intent,
    PhysicsIntent,
    ObservableType,
    ParameterType,
    FigureType,
)


class TestObservableDetection:
    """Test observable type detection."""
    
    def test_limit_1d_detection(self):
        """Limit questions should be classified as limit_1d."""
        questions = [
            "What is the 95% CL upper limit on stop production at 500 GeV?",
            "What limit does the analysis set on the cross section?",
            "What is the excluded cross section for m=1 TeV?",
        ]
        for q in questions:
            intent = parse_physics_intent(q)
            assert intent.observable == ObservableType.LIMIT_1D, f"Failed for: {q}"
            assert intent.legacy_intent == "limit_1d"
    
    def test_limit_2d_detection(self):
        """2D exclusion questions should be classified as limit_2d."""
        questions = [
            "Show me the two-dimensional exclusion contour",
            "What is the 2D limit in the mass vs lifetime plane?",
            "Show the exclusion heatmap",
        ]
        for q in questions:
            intent = parse_physics_intent(q)
            assert intent.observable == ObservableType.LIMIT_2D, f"Failed for: {q}"
            assert intent.dimensionality == 2
    
    def test_efficiency_detection(self):
        """Efficiency questions should be detected."""
        questions = [
            "What is the selection efficiency at 800 GeV?",
            "Show the trigger efficiency vs mass",
            "What is the reconstruction efficiency?",
        ]
        for q in questions:
            intent = parse_physics_intent(q)
            assert intent.observable == ObservableType.EFFICIENCY, f"Failed for: {q}"


class TestParameterExtraction:
    """Test physics parameter extraction."""
    
    def test_mass_extraction_gev(self):
        """Mass in GeV should be extracted."""
        intent = parse_physics_intent("What is the limit at 500 GeV?")
        assert len(intent.target_parameters) >= 1
        mass_param = next((p for p in intent.target_parameters if p.param_type == ParameterType.MASS), None)
        assert mass_param is not None
        assert mass_param.value == 500
        assert mass_param.unit == "GeV"
    
    def test_mass_extraction_tev(self):
        """Mass in TeV should be converted to GeV."""
        intent = parse_physics_intent("What is the limit at 1.5 TeV?")
        mass_param = next((p for p in intent.target_parameters if p.param_type == ParameterType.MASS), None)
        assert mass_param is not None
        assert mass_param.value == 1500  # Converted to GeV
    
    def test_lifetime_extraction(self):
        """Lifetime/cτ should be extracted."""
        intent = parse_physics_intent("What is the limit for cτ = 100 mm?")
        ctau_param = next((p for p in intent.target_parameters if p.param_type == ParameterType.CTAU), None)
        assert ctau_param is not None
        assert ctau_param.value == 100


class TestEvidenceRequirements:
    """Test evidence requirement inference."""
    
    def test_limit_requires_figure(self):
        """Limit questions should require figure evidence."""
        intent = parse_physics_intent("What is the 95% CL limit at 500 GeV?")
        assert intent.evidence.figure is True
        assert intent.evidence.requires_plot_generation is True
    
    def test_limit_figure_type(self):
        """Limit questions should expect limit_1d_band figure type."""
        intent = parse_physics_intent("What is the upper limit?")
        assert intent.evidence.figure_type == FigureType.LIMIT_1D_BAND
    
    def test_efficiency_requires_figure(self):
        """Efficiency questions should require figure evidence."""
        intent = parse_physics_intent("What is the efficiency vs mass?")
        assert intent.evidence.figure is True
        assert intent.evidence.figure_type == FigureType.EFFICIENCY
    
    def test_observed_vs_expected_detection(self):
        """Questions about observed vs expected should flag comparison."""
        intent = parse_physics_intent("Compare the observed and expected limits")
        assert intent.evidence.requires_observed_vs_expected is True
    
    def test_band_interpretation_detection(self):
        """Questions about sigma bands should flag band interpretation."""
        intent = parse_physics_intent("What do the 1σ and 2σ bands show?")
        assert intent.evidence.requires_band_interpretation is True


class TestExplicitReferences:
    """Test explicit figure/table reference detection."""
    
    def test_figure_reference(self):
        """Explicit figure references should be detected."""
        intent = parse_physics_intent("What does Figure 3 show?")
        assert intent.explicit_figure_ref == 3
        assert intent.evidence.figure is True
    
    def test_table_reference(self):
        """Explicit table references should be detected."""
        intent = parse_physics_intent("What are the values in Table 2?")
        assert intent.explicit_table_ref == 2
        assert intent.evidence.table is True


class TestPhysicsProcess:
    """Test physics process detection."""
    
    def test_stop_detection(self):
        """Stop/squark mentions should be detected."""
        intent = parse_physics_intent("What is the stop mass limit?")
        assert intent.physics_process == "stop"
    
    def test_hscp_detection(self):
        """HSCP mentions should be detected."""
        intent = parse_physics_intent("What is the HSCP cross section limit?")
        assert intent.physics_process == "hscp"
    
    def test_llp_detection(self):
        """LLP/displaced mentions should be detected."""
        intent = parse_physics_intent("What is the limit on long-lived particles?")
        assert intent.physics_process == "llp"


class TestGraphQuestion:
    """Test is_graph_question property."""
    
    def test_limit_is_graph_question(self):
        """Limit questions are graph questions."""
        intent = parse_physics_intent("What is the 95% CL limit?")
        assert intent.is_graph_question is True
    
    def test_efficiency_is_graph_question(self):
        """Efficiency questions are graph questions."""
        intent = parse_physics_intent("What is the efficiency?")
        assert intent.is_graph_question is True
    
    def test_yield_not_graph_question(self):
        """Yield questions are not graph questions."""
        intent = parse_physics_intent("What is the event yield?")
        assert intent.is_graph_question is False


class TestLegacyCompatibility:
    """Test backwards compatibility with legacy intent system."""
    
    def test_legacy_intent_limit(self):
        intent = parse_physics_intent("What is the 95% CL upper limit?")
        assert intent.legacy_intent == "limit_1d"
    
    def test_legacy_intent_efficiency(self):
        intent = parse_physics_intent("What is the selection efficiency?")
        assert intent.legacy_intent == "efficiency"
    
    def test_legacy_intent_2d(self):
        intent = parse_physics_intent("Show the 2D exclusion contour")
        assert intent.legacy_intent == "exclusion_2d"
    
    def test_legacy_intent_other(self):
        intent = parse_physics_intent("What is the paper about?")
        assert intent.legacy_intent == "other"


class TestToDict:
    """Test serialization to dict."""
    
    def test_to_dict_complete(self):
        """to_dict should return complete serializable dict."""
        intent = parse_physics_intent("What is the 95% CL limit at 500 GeV for stop?")
        d = intent.to_dict()
        
        assert "observable" in d
        assert "dimensionality" in d
        assert "confidence" in d
        assert "target_parameters" in d
        assert "evidence" in d
        assert "physics_process" in d
        assert "legacy_intent" in d
        
        # Should be JSON serializable
        import json
        json.dumps(d)  # Should not raise


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
