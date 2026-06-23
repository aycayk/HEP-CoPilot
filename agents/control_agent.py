"""Source consistency checks for evidence-grounded answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class ControlAgent:
    """Check source support before a synthesized answer is accepted."""

    require_sources: bool = True

    def validate(self, response: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
        """Return a pass/fail validation result with explicit reasons."""

        reasons: list[str] = []
        answer = str(response.get("answer") or "").strip()
        sources = response.get("sources") or []

        if not answer:
            reasons.append("empty_answer")
        if self.require_sources and not sources and not evidence:
            reasons.append("missing_sources")

        return {
            "agent": "ControlAgent",
            "passed": not reasons,
            "reasons": reasons,
        }
