"""Deterministic plot reconstruction agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from utils.plot_factory import build_limit_curve


@dataclass
class PlotterAgent:
    """Reconstruct simple curves from structured HEPData-derived records."""

    x_key: str = "x"
    y_key: str = "y"

    def reconstruct_curve(self, records: Sequence[Mapping[str, Any]], name: str = "HEPData curve") -> dict[str, Any]:
        """Build a deterministic figure payload from numeric records."""

        x_values: list[float] = []
        y_values: list[float] = []
        for record in records:
            if self.x_key in record and self.y_key in record:
                x_values.append(float(record[self.x_key]))
                y_values.append(float(record[self.y_key]))

        figure = build_limit_curve(x_values, y_values, name=name)
        return {
            "agent": "PlotterAgent",
            "figure": figure,
            "points": len(x_values),
            "source": "structured_hepdata_records",
        }
