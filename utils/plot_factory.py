"""Deterministic plot construction helpers for HEPData-derived records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class PlotTrace:
    """Minimal serializable line trace."""

    x: list[float]
    y: list[float]
    mode: str
    name: str


@dataclass
class PlotFigure:
    """Minimal figure object used by smoke tests and service-free demos."""

    data: list[PlotTrace]
    layout: dict[str, Any]


def build_limit_curve(x: Sequence[float], y: Sequence[float], name: str = "Limit") -> PlotFigure:
    """Build a deterministic line plot from structured numerical records."""

    return PlotFigure(
        data=[PlotTrace(x=list(x), y=list(y), mode="lines+markers", name=name)],
        layout={
            "xaxis_title": "Mass or lifetime parameter",
            "yaxis_title": "Observed or expected limit",
            "showlegend": True,
        },
    )
