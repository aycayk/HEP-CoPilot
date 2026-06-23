"""Agent routing rules for HEP-CoPilot."""

from __future__ import annotations


AGENT_ORDER = [
    "text",
    "table",
    "figure_data",
    "equation",
    "terminologist",
    "reasoning",
    "plotter",
    "synthesis",
    "control",
]


def route_agents(suggested_agents: list[str]) -> list[str]:
    """Return a stable execution order with synthesis and control appended."""

    requested = set(suggested_agents)
    requested.update({"synthesis", "control"})
    return [agent for agent in AGENT_ORDER if agent in requested]
