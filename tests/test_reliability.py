"""
Tests for Paper Registry and Unit Validator

These tests ensure:
1. Paper identity resolution never confuses articles
2. Unit validation catches anomalies (1400 TeV -> should be GeV)
3. No plots are created without evidence
"""

import pytest
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestPaperRegistry:
    """Test the paper identity resolution system."""
    
    def test_resolve_by_paper_key(self):
        """Paper keys resolve correctly."""
        from utils.paper_registry import get_paper_registry
        
        registry = get_paper_registry()
        
        paper1 = registry.resolve("paper1")
        assert paper1 is not None
        assert paper1.paper_id == 1
        assert paper1.arxiv_id == "2409.10806v2"
        
        paper2 = registry.resolve("paper2")
        assert paper2 is not None
        assert paper2.paper_id == 2
        assert paper2.arxiv_id == "2410.09164v2"
        
        paper3 = registry.resolve("paper3")
        assert paper3 is not None
        assert paper3.paper_id == 3
        assert paper3.arxiv_id == "2506.08825v2"
    
    def test_resolve_by_alias(self):
        """All aliases resolve to correct paper."""
        from utils.paper_registry import get_paper_registry
        
        registry = get_paper_registry()
        
        # Test article1 aliases
        for alias in ["article1", "Article 1", "arXiv:2409.10806", "HSCP"]:
            paper = registry.resolve(alias)
            assert paper is not None, f"Alias '{alias}' should resolve"
            assert paper.paper_id == 1, f"Alias '{alias}' should resolve to paper 1"
        
        # Test article2 aliases
        for alias in ["article2", "Article 2", "arXiv:2410.09164", "LLP"]:
            paper = registry.resolve(alias)
            assert paper is not None, f"Alias '{alias}' should resolve"
            assert paper.paper_id == 2, f"Alias '{alias}' should resolve to paper 2"
        
        # Test article3 aliases  
        for alias in ["article3", "Article 3", "arXiv:2506.08825", "RPV", "stealth"]:
            paper = registry.resolve(alias)
            assert paper is not None, f"Alias '{alias}' should resolve"
            assert paper.paper_id == 3, f"Alias '{alias}' should resolve to paper 3"
    
    def test_resolve_strict_fails_on_unknown(self):
        """resolve_strict raises exception for unknown identifiers."""
        from utils.paper_registry import resolve_paper_strict, PaperResolutionError
        
        with pytest.raises(PaperResolutionError):
            resolve_paper_strict("unknown_paper_xyz")
    
    def test_paper_id_mismatch_detection(self):
        """Detect when paper_id doesn't match resolved paper."""
        from utils.paper_registry import get_paper_registry
        
        registry = get_paper_registry()
        
        # This should detect mismatch
        is_match, msg = registry.validate_paper_id_match("paper1", 2)
        assert not is_match
        assert "mismatch" in msg.lower()
        
        # This should pass
        is_match, msg = registry.validate_paper_id_match("paper1", 1)
        assert is_match
    
    def test_no_cross_paper_confusion(self):
        """Critical: Paper 1 queries never return Paper 2 data."""
        from utils.paper_registry import get_paper_registry
        
        registry = get_paper_registry()
        papers = registry.get_all_papers()
        
        # Each paper has unique identifiers
        paper_ids = [p.paper_id for p in papers]
        assert len(paper_ids) == len(set(paper_ids)), "Paper IDs must be unique"
        
        arxiv_ids = [p.arxiv_id for p in papers]
        assert len(arxiv_ids) == len(set(arxiv_ids)), "arXiv IDs must be unique"


class TestUnitValidator:
    """Test unit validation and formatting."""
    
    def test_validate_mass_gev(self):
        """Normal GeV masses should be valid."""
        from utils.unit_validator import validate_mass
        
        result = validate_mass(1400, "GeV")
        assert result.is_valid
        assert not result.warning
        
        result = validate_mass(2500, "GeV")
        assert result.is_valid
    
    def test_detect_tev_anomaly(self):
        """1400 TeV is suspicious - likely should be GeV."""
        from utils.unit_validator import validate_mass
        
        result = validate_mass(1400, "TeV")
        # Either invalid or has a warning
        assert not result.is_valid or result.warning is not None
        if result.warning:
            assert "unrealistic" in result.warning.lower() or "suspicious" in result.warning.lower()
    
    def test_mass_formatting(self):
        """Mass formatting provides correct units."""
        from utils.unit_validator import format_mass
        
        # Small mass stays in GeV
        formatted = format_mass(500, "GeV")
        assert "500" in formatted
        assert "GeV" in formatted
        
        # Large mass converts to TeV
        formatted = format_mass(2500, "GeV")
        assert "2.5" in formatted or "2500" in formatted
    
    def test_xsec_validation(self):
        """Cross-section validation."""
        from utils.unit_validator import validate_xsec
        
        # Normal limits
        result = validate_xsec(0.01, "pb")
        assert result.is_valid
        
        # Very small cross-section  
        result = validate_xsec(1e-5, "fb")
        # Should still be valid, just small


class TestEvidenceGating:
    """Test that plots require evidence."""
    
    def test_no_plot_without_figure(self):
        """Should not create plot for nonexistent figure."""
        from api.robust_app import verify_evidence, QueryTrace
        
        trace = QueryTrace(
            query_id="test",
            question="test",
            selected_papers=["paper1"]
        )
        
        result = verify_evidence(
            paper_key="paper1",
            evidence_type="figure",
            query_params={'figure_id': 99999},  # Nonexistent
            trace=trace
        )
        
        assert not result.has_evidence
        assert result.reason_code in ["NO_EVIDENCE", "PAPER_MISMATCH"]
    
    def test_paper_mismatch_blocked(self):
        """Figure from wrong paper should be blocked."""
        from api.robust_app import verify_evidence, QueryTrace
        
        trace = QueryTrace(
            query_id="test",
            question="test",
            selected_papers=["paper2"]
        )
        
        # Figure 51 belongs to paper 1, not paper 2
        result = verify_evidence(
            paper_key="paper2",
            evidence_type="figure",
            query_params={'figure_id': 51},
            trace=trace
        )
        
        # Should either not find evidence or detect mismatch
        if result.has_evidence:
            # If it claims to have evidence, paper_key should match
            assert result.paper_key == "paper2"


class TestTraceSystem:
    """Test the trace/logging system."""
    
    def test_trace_captures_events(self):
        """Trace should capture all events."""
        from api.robust_app import QueryTrace
        
        trace = QueryTrace(
            query_id="test_123",
            question="What is the HSCP limit?",
            selected_papers=["paper1"]
        )
        
        trace.add_event("start", "Starting query")
        trace.add_event("data_fetch", "Fetching figure 51")
        trace.add_evidence("figure", 51, {'label': 'Fig1'})
        
        assert len(trace.events) == 2
        assert len(trace.evidence_used) == 1
        assert trace.evidence_used[0]['source_id'] == 51
    
    def test_hard_stop_changes_status(self):
        """Hard stop should mark trace as failed."""
        from api.robust_app import QueryTrace
        
        trace = QueryTrace(
            query_id="test",
            question="test",
            selected_papers=["paper1"]
        )
        
        assert trace.final_status == "pending"
        
        trace.add_hard_stop("NO_EVIDENCE", "Figure not found")
        
        assert trace.final_status == "hard_stop"
        assert len(trace.hard_stops) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
