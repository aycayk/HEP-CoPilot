"""Physics-aware comparison and interpretation agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class ReasoningAgent:
    """Compare evidence across papers while keeping assumptions explicit."""

    def compare(self, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Group retrieved evidence by paper and report comparison scope."""

        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for item in evidence:
            paper = str(item.get("paper_key") or item.get("paper_id") or "unknown")
            grouped.setdefault(paper, []).append(item)

        return {
            "agent": "ReasoningAgent",
            "papers_compared": sorted(grouped),
            "evidence_count": len(evidence),
            "interpretation": (
                "Comparison is limited to retrieved publication and HEPData evidence. "
                "No raw collision data or collaboration statistical model is reinterpreted."
            ),
        }

    def identify_coverage_gaps(self, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Identify missing-signature notes from evidence metadata."""

        gaps = sorted(
            {
                str(item["coverage_gap"])
                for item in evidence
                if item.get("coverage_gap")
            }
        )
        return {"agent": "ReasoningAgent", "coverage_gaps": gaps}
