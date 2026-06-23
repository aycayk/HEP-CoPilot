"""Figure and HEPData bin-level retrieval agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class FigureDataAgent:
    """Retrieve figure records and structured HEPData bin values."""

    retriever: Any | None = None
    top_k: int = 5

    def retrieve(self, query: str, paper_id: str | None = None) -> list[Mapping[str, Any]]:
        """Return figure or bin-level records relevant to a query."""

        if self.retriever is None:
            return []
        if hasattr(self.retriever, "retrieve_figures"):
            return list(self.retriever.retrieve_figures(query, paper_id=paper_id, top_k=self.top_k))
        if hasattr(self.retriever, "retrieve"):
            return list(self.retriever.retrieve(query, paper_id=paper_id, top_k=self.top_k))
        return []

    def extract_numeric_records(self, evidence: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """Filter retrieved evidence to records that carry numerical bin data."""

        numeric_records: list[Mapping[str, Any]] = []
        for item in evidence:
            if item.get("bins") or item.get("bin_data") or item.get("y_value") is not None:
                numeric_records.append(item)
        return numeric_records
