"""Service-free plot reconstruction smoke test."""

from __future__ import annotations

from utils.plot_factory import build_limit_curve


def test_build_limit_curve_from_synthetic_data() -> None:
    fig = build_limit_curve([1000.0, 1200.0], [0.12, 0.08], name="Observed")

    assert len(fig.data) == 1
    assert tuple(fig.data[0].x) == (1000.0, 1200.0)
    assert tuple(fig.data[0].y) == (0.12, 0.08)
    assert fig.data[0].name == "Observed"
