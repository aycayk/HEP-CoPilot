"""Cross-paper retrieval helpers for the HEP-CoPilot prototype."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class MultiPaperRetriever:
    """Group local evidence records by paper for cross-paper comparison."""

    records: Sequence[Mapping[str, Any]]

    def group_by_paper(self) -> dict[str, list[dict[str, Any]]]:
        """Return records grouped by paper identifier."""

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in self.records:
            paper = str(record.get("paper_key") or record.get("paper_id") or "unknown")
            grouped[paper].append(dict(record))
        return dict(grouped)

    def search_across_papers(self, query: str, top_k_per_paper: int = 3) -> dict[str, list[dict[str, Any]]]:
        """Run token-overlap search independently within each paper group."""

        from retrieval.hybrid_retriever import HybridRetriever

        results: dict[str, list[dict[str, Any]]] = {}
        for paper, records in self.group_by_paper().items():
            results[paper] = HybridRetriever(records).search(query, top_k=top_k_per_paper)
        return results
