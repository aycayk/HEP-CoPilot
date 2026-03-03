"""
Tests for Observable Consistency Guard

Tests the physics-consistency check that prevents the system from
using a figure about particle X to answer a question about particle Y.
"""

import pytest
from utils.observable_guard import (
    ParticleType,
    ObservableType,
    extract_particles_from_text,
    extract_observable_from_text,
    extract_question_physics,
    extract_figure_physics,
    check_observable_consistency,
    filter_consistent_figures,
    are_particles_compatible,
)


class TestParticleExtraction:
    """Tests for particle extraction from text."""
    
    def test_gluino_extraction(self):
        """Gluino should be detected in various forms."""
        texts = [
            "What is the gluino mass limit?",
            "m_gluino = 1500 GeV",
            "gluino R-hadron",
        ]
        for text in texts:
            particles = extract_particles_from_text(text)
            assert ParticleType.GLUINO in particles, f"Gluino not found in: {text}"
    
    def test_stop_extraction(self):
        """Stop/top squark should be detected."""
        texts = [
            "top squark pair production",
            "stop mass limit",
            "top squark cross section",
        ]
        for text in texts:
            particles = extract_particles_from_text(text)
            assert ParticleType.STOP in particles, f"Stop not found in: {text}"
    
    def test_no_particle_in_generic_text(self):
        """Generic physics text shouldn't match specific particles."""
        text = "The cross section limit at 95% CL"
        particles = extract_particles_from_text(text)
        # Should be empty or only have UNKNOWN (if we add that)
        assert ParticleType.GLUINO not in particles
        assert ParticleType.STOP not in particles
    
    def test_multiple_particles(self):
        """Text mentioning multiple particles should extract all."""
        text = "gluino decaying to stop and neutralino"
        particles = extract_particles_from_text(text)
        assert ParticleType.GLUINO in particles
        assert ParticleType.NEUTRALINO in particles


class TestObservableExtraction:
    """Tests for observable type extraction."""
    
    def test_mass_limit(self):
        """Mass limit queries should be identified."""
        texts = [
            "What is the gluino mass limit?",
            "lower limit on the stop mass",
            "excluded mass region",
        ]
        for text in texts:
            obs = extract_observable_from_text(text)
            assert obs == ObservableType.MASS_LIMIT, f"Expected mass_limit for: {text}"
    
    def test_cross_section_limit(self):
        """Cross section limit queries should be identified."""
        texts = [
            "cross section limit",
            "limit on the production cross-section",
        ]
        for text in texts:
            obs = extract_observable_from_text(text)
            assert obs == ObservableType.CROSS_SECTION_LIMIT, f"Expected cross_section_limit for: {text}"


class TestParticleCompatibility:
    """Tests for particle compatibility rules."""
    
    def test_same_particle_compatible(self):
        """Same particle should always be compatible."""
        assert are_particles_compatible(ParticleType.GLUINO, ParticleType.GLUINO)
        assert are_particles_compatible(ParticleType.STOP, ParticleType.STOP)
    
    def test_unknown_always_compatible(self):
        """UNKNOWN should be compatible with anything."""
        assert are_particles_compatible(ParticleType.UNKNOWN, ParticleType.GLUINO)
        assert are_particles_compatible(ParticleType.STOP, ParticleType.UNKNOWN)
    
    def test_gluino_stop_incompatible(self):
        """Gluino and stop should be incompatible."""
        assert not are_particles_compatible(ParticleType.GLUINO, ParticleType.STOP)
        assert not are_particles_compatible(ParticleType.STOP, ParticleType.GLUINO)
    
    def test_gluino_slepton_incompatible(self):
        """Gluino and slepton should be incompatible."""
        assert not are_particles_compatible(ParticleType.GLUINO, ParticleType.SLEPTON)


class TestConsistencyCheck:
    """Tests for the main consistency check function."""
    
    def test_gluino_question_stop_figure_rejected(self):
        """Gluino question with stop figure should be CRITICAL rejection."""
        result = check_observable_consistency(
            question="What is the gluino mass limit?",
            figure_caption="Expected and observed 95% CL upper limit on top squark pair production cross section",
        )
        assert not result.is_consistent
        assert result.severity == "critical"
        assert "gluino" in result.mismatch_reason.lower()
        assert "stop" in result.mismatch_reason.lower()
    
    def test_gluino_question_gluino_figure_accepted(self):
        """Gluino question with gluino figure should be accepted."""
        result = check_observable_consistency(
            question="What is the gluino mass limit?",
            figure_caption="Cross section limits for gluino R-hadrons as function of gluino mass",
        )
        assert result.is_consistent
        assert result.severity == "none"
    
    def test_stop_question_stop_figure_accepted(self):
        """Stop question with stop figure should be accepted."""
        result = check_observable_consistency(
            question="What is the top squark mass limit?",
            figure_caption="Expected and observed 95% CL upper limit on top squark pair production",
        )
        assert result.is_consistent
        assert result.severity == "none"
    
    def test_generic_question_any_figure_accepted(self):
        """Generic question without specific particle should accept any figure."""
        result = check_observable_consistency(
            question="What is the 95% CL upper limit?",
            figure_caption="Expected and observed 95% CL upper limit on top squark pair production",
        )
        # Should not reject since question doesn't specify a particle
        assert result.is_consistent or result.severity != "critical"


class TestFilterConsistentFigures:
    """Tests for filtering multiple figures."""
    
    def test_filter_removes_inconsistent(self):
        """Filter should remove inconsistent figures."""
        figures = [
            {"figure_id": 1, "caption": "gluino cross section limit"},
            {"figure_id": 2, "caption": "top squark cross section limit"},
            {"figure_id": 3, "caption": "stop pair production limit"},
        ]
        
        consistent, rejections = filter_consistent_figures(
            question="What is the gluino mass limit?",
            figures=figures,
            reject_critical=True,
        )
        
        # Only figure 1 (gluino) should remain
        assert len(consistent) == 1
        assert consistent[0]["figure_id"] == 1
        
        # Figures 2 and 3 (stop) should be rejected
        assert len(rejections) == 2
    
    def test_filter_keeps_all_when_question_generic(self):
        """All figures kept when question doesn't specify particle."""
        figures = [
            {"figure_id": 1, "caption": "gluino cross section"},
            {"figure_id": 2, "caption": "stop cross section"},
        ]
        
        consistent, rejections = filter_consistent_figures(
            question="Show me the exclusion limits",
            figures=figures,
            reject_critical=True,
        )
        
        # Both should be kept (question is generic)
        assert len(consistent) == 2
        assert len(rejections) == 0


class TestQuestionPhysicsExtraction:
    """Tests for full question physics extraction."""
    
    def test_gluino_mass_limit_question(self):
        """Full extraction for gluino mass limit question."""
        result = extract_question_physics("What is the gluino mass limit?")
        
        assert result.primary_particle == ParticleType.GLUINO
        assert result.observable == ObservableType.MASS_LIMIT
        assert result.confidence > 0.7
    
    def test_stop_cross_section_question(self):
        """Full extraction for stop cross section question."""
        result = extract_question_physics("What is the stop pair production cross section limit?")
        
        assert result.primary_particle == ParticleType.STOP
        assert result.observable == ObservableType.CROSS_SECTION_LIMIT


class TestFigurePhysicsExtraction:
    """Tests for figure physics extraction."""
    
    def test_stop_figure_caption(self):
        """Figure caption mentioning stop should extract correctly."""
        result = extract_figure_physics(
            caption="Expected and observed 95% CL upper limit on top squark pair production cross section as a function of top squark mass",
            figure_id=82,
        )
        
        assert result.primary_particle == ParticleType.STOP
        assert result.figure_id == 82
    
    def test_gluino_figure_caption(self):
        """Figure caption mentioning gluino should extract correctly."""
        result = extract_figure_physics(
            caption="Selection efficiency for gluino R-hadron samples",
            figure_id=34,
        )
        
        assert result.primary_particle == ParticleType.GLUINO


# Integration test that requires database
@pytest.mark.integration
class TestObservableGuardIntegration:
    """Integration tests requiring database connection."""
    
    def test_search_figures_returns_tuple(self):
        """GraphAgent.search_figures should return (figures, rejections) tuple."""
        pytest.importorskip("database.db_manager")
        
        from agents.graph_agent import GraphAgent
        agent = GraphAgent()
        
        result = agent.search_figures("What is the gluino mass limit?", top_k=3)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        figures, rejections = result
        assert isinstance(figures, list)
        assert isinstance(rejections, list)
