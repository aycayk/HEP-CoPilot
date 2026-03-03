"""Plotly plotting helpers.

Goals:
- Deterministic plotting for common HEPData bin tables (x_mid/y_value/y_error).
- Optional LLM-assisted plot specification (validated JSON) for generic DataFrames.

This module is intentionally conservative: it does not execute arbitrary code returned
by an LLM. It only accepts a small JSON schema and maps it to Plotly Express calls.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional


@dataclass(frozen=True)
class PlotSpec:
    """A small, safe subset of Plotly parameters."""

    type: str  # one of: line, scatter, bar, area, pie
    x: Optional[str] = None
    y: Optional[str] = None
    names: Optional[str] = None
    values: Optional[str] = None
    color: Optional[str] = None
    title: Optional[str] = None
    error_y: Optional[str] = None


_ALLOWED_TYPES = {"line", "scatter", "bar", "area", "pie"}


def _safe_json_loads(s: str) -> Dict[str, Any]:
    # Strip common code-fence wrappers defensively.
    s = (s or "").strip()
    s = re.sub(r"^```(?:json|python)?\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"```\s*$", "", s).strip()
    return json.loads(s)


def plot_spec_from_dict(d: Dict[str, Any]) -> PlotSpec:
    if not isinstance(d, dict):
        raise ValueError("Plot spec must be a JSON object")

    t = str(d.get("type") or "").strip().lower()
    if t not in _ALLOWED_TYPES:
        raise ValueError(f"Unsupported plot type: {t!r}")

    # Normalize keys
    def _get_str(k: str) -> Optional[str]:
        v = d.get(k)
        if v is None:
            return None
        if isinstance(v, list):
            # Some LLMs return ["col"]; accept that.
            v = v[0] if v else None
        if v is None:
            return None
        return str(v)

    spec = PlotSpec(
        type=t,
        x=_get_str("x"),
        y=_get_str("y"),
        names=_get_str("names"),
        values=_get_str("values"),
        color=_get_str("color"),
        title=_get_str("title"),
        error_y=_get_str("error_y"),
    )

    if spec.type == "pie":
        if not spec.names or not spec.values:
            raise ValueError("Pie requires 'names' and 'values'")
    else:
        if not spec.x or not spec.y:
            raise ValueError(f"{spec.type} requires 'x' and 'y'")

    return spec


def infer_hepdata_axes(df) -> PlotSpec:
    """Infer a good default plot for a HEPData bin DataFrame.

    Expects columns like x_mid, y_value, y_error.
    """
    cols = set(getattr(df, "columns", []))
    x = "x_mid" if "x_mid" in cols else ("x" if "x" in cols else None)
    y = "y_value" if "y_value" in cols else ("y" if "y" in cols else None)
    err = "y_error" if "y_error" in cols else None

    if not x or not y:
        raise ValueError("Could not infer x/y columns for HEPData bins")

    return PlotSpec(type="scatter", x=x, y=y, error_y=err)


def plot_from_spec(df, spec: PlotSpec):
    """Create a plotly Figure from a safe PlotSpec."""
    try:
        import plotly.express as px
    except Exception as e:
        raise ImportError("Plotly is not installed. Install 'plotly' to enable plotting.") from e

    common: Dict[str, Any] = {}
    if spec.title:
        common["title"] = spec.title
    if spec.color:
        common["color"] = spec.color

    if spec.type == "pie":
        return px.pie(df, names=spec.names, values=spec.values, **common)

    # error_y is supported by scatter/line/bar in px.
    if spec.error_y:
        common["error_y"] = spec.error_y

    if spec.type == "scatter":
        return px.scatter(df, x=spec.x, y=spec.y, **common)
    if spec.type == "line":
        return px.line(df, x=spec.x, y=spec.y, **common)
    if spec.type == "bar":
        return px.bar(df, x=spec.x, y=spec.y, **common)
    if spec.type == "area":
        return px.area(df, x=spec.x, y=spec.y, **common)

    raise ValueError(f"Unsupported plot type: {spec.type}")


def compute_symmetric_error(df, *, plus_col: str, minus_col: str, out_col: str = "y_error"):
    """Compute symmetric error from +/- columns.

    Stores max(|plus|, |minus|) in out_col.
    """
    df[out_col] = df[[plus_col, minus_col]].abs().max(axis=1)
    return df


def suggest_plot_spec_with_ollama(*, ollama_client, question: str, df, model: str = "llama3.2") -> PlotSpec:
    """Ask an Ollama LLM for a PlotSpec JSON, then validate it.

    This is similar to the snippet you shared, but safer: the model returns JSON spec,
    we validate it, and we never execute generated code.
    """
    # Keep context small: just column names and a few example rows.
    cols = list(getattr(df, "columns", []))
    preview_rows = []
    try:
        preview_rows = df.head(5).to_dict(orient="records")
    except Exception:
        preview_rows = []

    graph_prompt = (
        "ONLY return a single JSON object describing the most suitable Plotly Express plot for the question and dataframe. "
        "No explanation, no markdown, no code fences.\n"
        "Allowed types: line, scatter, bar, area, pie.\n"
        "Schema:\n"
        "{\"type\": \"line|scatter|bar|area|pie\", \"x\": \"col\", \"y\": \"col\", "
        " \"error_y\": \"col\" (optional), \"color\": \"col\" (optional), \"title\": \"...\" (optional)}\n"
        "For pie, use {\"type\": \"pie\", \"names\": \"col\", \"values\": \"col\", \"title\": \"...\"}.\n"
        "Do NOT invent column names; choose from the provided column list."
    )

    user = (
        f"Question: {question}\n"
        f"Columns: {cols}\n"
        f"Preview rows: {preview_rows}"
    )

    resp = ollama_client.generate(model=model, prompt=f"{graph_prompt}\n\n{user}", options={"temperature": 0.0})
    content = resp.get("response") if isinstance(resp, dict) else str(resp)

    d = _safe_json_loads(content)
    return plot_spec_from_dict(d)
