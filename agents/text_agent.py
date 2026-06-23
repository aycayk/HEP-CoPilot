"""Text evidence retrieval agent for publication-level material."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass
class TextAgent:
    """Retrieve and summarize publication-level textual evidence."""

    retriever: Any | None = None
    top_k: int = 5

    def retrieve(self, query: str, paper_id: str | None = None) -> list[Mapping[str, Any]]:
        """Return textual evidence records for a query."""

        if self.retriever is None:
            return []
        if hasattr(self.retriever, "retrieve_text"):
            return list(self.retriever.retrieve_text(query, paper_id=paper_id, top_k=self.top_k))
        if hasattr(self.retriever, "retrieve"):
            return list(self.retriever.retrieve(query, paper_id=paper_id, top_k=self.top_k))
        return []

    def summarize(self, query: str, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Create a compact, source-preserving summary."""

        snippets = []
        sources = []
        for item in evidence[: self.top_k]:
            text = str(item.get("text") or item.get("content") or item.get("section_text") or "")
            if text:
                snippets.append(text.strip())
            source = item.get("source") or item.get("section") or item.get("paper_id")
            if source:
                sources.append(source)

        return {
            "agent": "TextAgent",
            "query": query,
            "summary": "\n\n".join(snippets),
            "sources": sources,
            "evidence_count": len(evidence),
        }


@dataclass
class TextEvidence:
    """Minimal text evidence container used by lightweight tests and demos."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
