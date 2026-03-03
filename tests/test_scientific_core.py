
import pytest
from agents.reasoning_agent import BSMReasoningAgent, EvidenceItem
from utils.physics_units import PhysicsUnitUtils
from agents.plotter_agent import PlotterAgent, PlotSeries
from unittest.mock import MagicMock, patch

@pytest.fixture
def mock_ollama():
    with patch('agents.reasoning_agent.get_ollama_client') as mock_ollama:
        with patch('agents.reasoning_agent.log_reasoning_trace') as mock_log:
            yield mock_ollama, mock_log

class TestScientificCore:
    def test_unit_normalization(self):
        """Test unit conversion logic."""
        # xsec
        val, unit = PhysicsUnitUtils.normalize_value(1000, 'fb', 'xsec')
        assert val == 1.0
        assert unit == 'pb'
        
        # energy
        val, unit = PhysicsUnitUtils.normalize_value(1.5, 'TeV', 'energy')
        assert val == 1500.0
        assert unit == 'GeV'
        
    def test_compatibility_check(self, mock_ollama):
        """Test topology and energy checks."""
        agent = BSMReasoningAgent()
        
        # Compatible
        p1 = {'metadata': {'topology': 'T2tt', 'energy': '13 TeV'}}
        p2 = {'metadata': {'topology': 'T2tt', 'energy': '13 TeV'}}
        valid, msg = agent._check_scientific_compatibility([p1, p2])
        assert valid is True
        
        # Incompatible Topology
        p3 = {'metadata': {'topology': 'T2bW', 'energy': '13 TeV'}}
        valid, msg = agent._check_scientific_compatibility([p1, p3])
        assert valid is False
        assert "Topology mismatch" in msg[0]
        
        # Incompatible Energy
        p4 = {'metadata': {'topology': 'T2tt', 'energy': '8 TeV'}}
        valid, msg = agent._check_scientific_compatibility([p1, p4])
        assert valid is False
        assert "Energy mismatch" in msg[0]

    def test_reasoning_flow_with_normalization(self, mock_ollama):
        """Test full reasoning flow with mocked digits."""
        agent = BSMReasoningAgent()
        mock_client, mock_log = mock_ollama
        
        # Mock evidence with mixed units
        digits = [
            {'value': 1000.0, 'unit': 'fb', 'context': 'Limit A', 'source': 'Paper A'},
            {'value': 0.5, 'unit': 'pb', 'context': 'Limit B', 'source': 'Paper B'}
        ]
        
        # Manually invoke private normalization logic
        norm_digits, log = agent._normalize_digits(digits)
        
        # Verify log call (if needed, or just logic)
        # Note: test manually calls _normalize_digits, so log_reasoning_trace isn't called here
        # But if we were calling reason(), we'd need to mock arguments.
        
        assert len(norm_digits) == 2
        
        # 1000 fb -> 1.0 pb
        assert norm_digits[0]['value'] == 1.0
        assert norm_digits[0]['unit'] == 'pb'
        
        # 0.5 pb -> 0.5 pb
        assert norm_digits[1]['value'] == 0.5
        assert norm_digits[1]['unit'] == 'pb'
        
        # Log should mention the change
        assert len(log) == 1
        assert "1000.0 fb -> 1 pb" in log[0]

    def test_plotter_agent_overlap(self):
        """Test PlotterAgent logic (basic)."""
        pa = PlotterAgent()
        
        series1 = PlotSeries(
            name="S1", x_values=[100, 200], y_values=[10, 5], 
            x_unit="GeV", y_unit="pb", x_quantity="mass", y_quantity="xsec", 
            series_type="exclusion"
        )
        series2 = PlotSeries(
            name="S2", x_values=[150, 250], y_values=[0.008, 0.004], # 8 fb, 4 fb
            x_unit="GeV", y_unit="fb", x_quantity="mass", y_quantity="xsec",
            series_type="exclusion"
        )
        
        # Check compatibility directly
        # GeV vs GeV -> Compatible
        # pb vs fb -> Compatible
        valid, msgs = pa.check_compatibility([series1, series2])
        assert valid is True
