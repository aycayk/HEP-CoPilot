from agents.graph_agent import parse_figure_reference, GraphAgent
from unittest.mock import MagicMock, patch


def test_parse_figure_reference_basic():
    assert parse_figure_reference("What does figure 2 show?") == {"number": 2, "panel": None}


def test_parse_figure_reference_panel():
    assert parse_figure_reference("See Figure 3 left panel") == {"number": 3, "panel": "left"}


def test_rrf_fuses_and_scores_deterministically():
    # Avoid GraphAgent.__init__ (opens DB). Create a bare instance.
    agent = GraphAgent.__new__(GraphAgent)
    
    # Mock the database manager to avoid actual DB calls
    mock_db = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = (1,)  # Return paper_id=1
    mock_db.get_cursor.return_value.__enter__ = lambda x: mock_cursor
    mock_db.get_cursor.return_value.__exit__ = MagicMock(return_value=False)
    agent.db = mock_db

    dense = [
        {"figure_id": 10, "caption": "A"},
        {"figure_id": 20, "caption": "B"},
        {"figure_id": 30, "caption": "C"},
    ]
    sparse = [
        {"figure_id": 20, "caption": "B"},
        {"figure_id": 40, "caption": "D"},
    ]

    fused = agent._reciprocal_rank_fusion(dense, sparse, k=3, alpha=60)

    # Should return k results, with required keys.
    assert len(fused) == 3
    for item in fused:
        assert "figure_id" in item
        assert "rrf_score" in item
        assert item["retrieval_mode"] == "rrf"

    # Figure 20 appears in both lists, so it should rank first.
    assert fused[0]["figure_id"] == 20
