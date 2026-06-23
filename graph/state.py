"""Shared state containers for the HEP-CoPilot orchestration graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphState:
    """Minimal state passed through the research-prototype agent graph."""

    question: str
    selected_agents: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    sources: list[str] = field(default_factory=list)
