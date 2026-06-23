"""Hybrid lexical retriever used by the public HEP-CoPilot prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class HybridRetriever:
    """Combine simple keyword and fuzzy-style overlap scoring over local records."""

    records: Sequence[Mapping[str, Any]]

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return records ranked by token overlap.

        The full manuscript workflow can combine vector, full-text, and fuzzy
        retrieval in PostgreSQL. This public prototype keeps import-time
        behavior service-free.
        """

        tokens = {token.lower() for token in query.split() if len(token) > 2}
        scored: list[tuple[int, Mapping[str, Any]]] = []
        for record in self.records:
            text = " ".join(str(value) for value in record.values()).lower()
            score = sum(1 for token in tokens if token in text)
            if score:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [dict(record, score=score) for score, record in scored[:top_k]]
