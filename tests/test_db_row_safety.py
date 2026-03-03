# tests/test_db_row_safety.py
"""Tests for DB row normalization safety."""

import pytest
from typing import Any, Dict

from graph.agent_nodes import _normalize_db_row


class TestNormalizeDbRow:
    """Test _normalize_db_row handles different row formats."""
    
    def test_dict_row_passthrough(self):
        """Dict row should pass through unchanged."""
        row = {"caption": "Test caption", "observable": "cross section", "metadata": {}}
        result = _normalize_db_row(row, ["caption", "observable", "metadata"])
        assert result == row
    
    def test_tuple_row_mapping(self):
        """Tuple row should be mapped to dict by column position."""
        row = ("Test caption", "cross section", {"key": "value"})
        columns = ["caption", "observable", "metadata"]
        result = _normalize_db_row(row, columns)
        
        assert result["caption"] == "Test caption"
        assert result["observable"] == "cross section"
        assert result["metadata"] == {"key": "value"}
    
    def test_list_row_mapping(self):
        """List row should be mapped to dict by column position."""
        row = ["Caption text", "BR(H->bb)", None]
        columns = ["caption", "observable", "metadata"]
        result = _normalize_db_row(row, columns)
        
        assert result["caption"] == "Caption text"
        assert result["observable"] == "BR(H->bb)"
        assert result["metadata"] is None
    
    def test_partial_tuple(self):
        """Tuple with fewer elements than columns should work."""
        row = ("Only caption",)
        columns = ["caption", "observable", "metadata"]
        result = _normalize_db_row(row, columns)
        
        assert result["caption"] == "Only caption"
        assert "observable" not in result
    
    def test_none_row(self):
        """None row should return empty dict."""
        result = _normalize_db_row(None, ["caption", "observable"])
        assert result == {}
    
    def test_dict_like_object(self):
        """Objects with .get() method should work."""
        class DictLike:
            def __init__(self, data):
                self._data = data
            def get(self, key, default=None):
                return self._data.get(key, default)
            def __iter__(self):
                return iter(self._data)
            def keys(self):
                return self._data.keys()
            def items(self):
                return self._data.items()
        
        row = DictLike({"caption": "Test", "observable": "xs"})
        result = _normalize_db_row(row, ["caption", "observable"])
        # Should have converted to regular dict
        assert isinstance(result, dict)
