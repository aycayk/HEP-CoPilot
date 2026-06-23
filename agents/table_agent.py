"""Table evidence agent for parsed publication tables and HEPData tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class TableAgent:
    """Select table-like evidence and preserve row-level provenance."""

    top_k: int = 5

    def retrieve(self, query: str, records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """Return table records whose text contains any query token."""

        tokens = {token.lower() for token in query.split() if len(token) > 2}
        scored: list[tuple[int, Mapping[str, Any]]] = []
        for record in records:
            text = " ".join(str(value) for value in record.values()).lower()
            score = sum(1 for token in tokens if token in text)
            if score:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[: self.top_k]]

    def summarize(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Create a compact summary of selected table rows."""

        return {
            "agent": "TableAgent",
            "rows": [dict(record) for record in records[: self.top_k]],
            "evidence_count": len(records),
        }
