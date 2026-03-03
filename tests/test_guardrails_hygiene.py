import pytest
import sys
from unittest.mock import MagicMock, patch

# Mock psycopg2 before importing db_manager
sys.modules['psycopg2'] = MagicMock()
sys.modules['psycopg2.pool'] = MagicMock()
sys.modules['psycopg2.extras'] = MagicMock()

import database.db_manager # Enable patching
from agents.reasoning_agent import BSMReasoningAgent, ReasoningOutput, EvidenceItem
from agents.plotter_agent import PlotSeries, PlotSynthesisResult

class TestGuardrailsHygiene:
    
    @pytest.fixture
    def reasoning_agent(self):
        with patch('agents.reasoning_agent.get_ollama_client'), \
             patch('agents.reasoning_agent.log_reasoning_trace'):  # Mock logger
            agent = BSMReasoningAgent()
            agent.ollama = MagicMock()
            return agent

    def test_evidence_gating_empty(self, reasoning_agent):
        """Test that empty evidence triggers hard stop."""
        output = reasoning_agent.reason(
            question="What is the limit?",
            physics_intent={},
            evidence_items=[]
        )
        assert output.hard_stop is True
        assert "Insufficient evidence" in output.reasoning
        assert output.confidence == 0.0

    @patch('database.db_manager.DatabaseManager')
    @patch('agents.plotter_agent.PlotterAgent')
    def test_plot_hygiene_sorting_and_separation(self, mock_plotter_cls, mock_db_cls, reasoning_agent):
        """
        Test that _try_synthesize_plot:
        1. Separates series based on bin_data
        2. Sorts x-values
        3. Deduplicates x-values
        """
        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_plotter = MagicMock()
        mock_plotter_cls.return_value = mock_plotter
        
        # Mock Evidence with a figure source
        evidence = [EvidenceItem(source_type='figure', source_id=101, content="fig")]
        
        # Mock DB Returns
        # 1. Figure Metadata
        mock_db.execute_query.side_effect = [
            # First call: Figure Metadata
            [{'figure_id': 101, 'observable': 'mass', 'y_variables': ['Limit [pb]']}],
            # Second call: Bins (Unsorted, Mixed Series, Duplicates)
            [
                {'x_mid': 100, 'y_value': 10, 'y_error': 1, 'bin_data': {'series_label': 'Series A'}},
                {'x_mid': 300, 'y_value': 5, 'y_error': 1, 'bin_data': {'series_label': 'Series A'}}, # Out of order
                {'x_mid': 200, 'y_value': 8, 'y_error': 1, 'bin_data': {'series_label': 'Series A'}},
                {'x_mid': 200, 'y_value': 8, 'y_error': 1, 'bin_data': {'series_label': 'Series A'}}, # Duplicate
                
                {'x_mid': 150, 'y_value': 2, 'y_error': 0.1, 'bin_data': {'series_label': 'Series B'}},
                {'x_mid': 250, 'y_value': 1, 'y_error': 0.1, 'bin_data': {'series_label': 'Series B'}},
            ]
        ]
        
        # Call method
        reasoning_agent._try_synthesize_plot("plot this", evidence)
        
        # Verify Plotter was called with CLEAN data
        args, kwargs = mock_plotter.synthesize_plot.call_args
        series_list = args[0]
        
        assert len(series_list) == 2
        
        # Verify Series A
        series_a = next(s for s in series_list if "Series A" in s.name)
        assert series_a.x_values == [100.0, 200.0, 300.0] # Sorted and Deduped (200 appears once)
        assert series_a.y_values == [10.0, 8.0, 5.0]      # Corresponding Y
        
        # Verify Series B
        series_b = next(s for s in series_list if "Series B" in s.name)
        assert series_b.x_values == [150.0, 250.0]

    def test_unknown_quantity_skip(self, reasoning_agent):
        """Test strict skip for unknown quantities (Anti-Hallucination)."""
        with patch('database.db_manager.DatabaseManager') as mock_db_cls:
            mock_db = MagicMock()
            mock_db_cls.return_value = mock_db
            
            evidence = [EvidenceItem(source_type='figure', source_id=999, content="fig")]
            
            # Mock Metadata with NO discernable quantity
            mock_db.execute_query.return_value = [
                {'figure_id': 999, 'observable': 'unknown_thing', 'y_variables': []}
            ]
            
            res = reasoning_agent._try_synthesize_plot("plot this", evidence)
            
            # Should fail gracefully or return empty result, NOT attempt to plot garbage
            assert res.success is False
            assert "No data series found" in res.messages[0]
