"""Equation retrieval and explanation agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass
class EquationAgent:
    """Retrieve parsed equations and preserve their analysis context."""

    retriever: Any | None = None
    top_k: int = 5

    def retrieve(self, query: str, paper_id: str | None = None) -> list[Mapping[str, Any]]:
        """Return equations relevant to a query."""

        if self.retriever is None:
            return []
        if hasattr(self.retriever, "retrieve_equations"):
            return list(self.retriever.retrieve_equations(query, paper_id=paper_id, top_k=self.top_k))
        if hasattr(self.retriever, "retrieve"):
            return list(self.retriever.retrieve(query, paper_id=paper_id, top_k=self.top_k))
        return []

    def explain(self, equation: Mapping[str, Any]) -> dict[str, Any]:
        """Return a source-preserving explanation payload for a parsed equation."""

        return {
            "agent": "EquationAgent",
            "equation": equation.get("latex") or equation.get("equation") or "",
            "context": equation.get("context") or equation.get("section_text") or "",
            "source": equation.get("source") or equation.get("paper_id"),
        }
