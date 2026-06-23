"""Evidence-grounded synthesis agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class SynthesisAgent:
    """Combine specialist-agent outputs into a source-grounded response."""

    max_items: int = 8

    def synthesize(self, query: str, agent_outputs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build a deterministic synthesis payload from existing evidence."""

        sections: list[str] = []
        sources: list[Any] = []

        for output in agent_outputs[: self.max_items]:
            answer = output.get("answer") or output.get("summary") or output.get("content")
            if answer:
                sections.append(str(answer).strip())
            output_sources = output.get("sources") or output.get("source")
            if isinstance(output_sources, list):
                sources.extend(output_sources)
            elif output_sources:
                sources.append(output_sources)

        return {
            "agent": "SynthesisAgent",
            "query": query,
            "answer": "\n\n".join(section for section in sections if section),
            "sources": list(dict.fromkeys(sources)),
            "evidence_count": len(agent_outputs),
        }
