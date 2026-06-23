"""Query classification for HEP-CoPilot."""

from __future__ import annotations


def classify_query(question: str) -> dict[str, object]:
    """Classify a query with deterministic keyword rules."""

    text = question.lower()
    suggested: list[str] = ["text"]
    if any(word in text for word in ["table", "yield", "row"]):
        suggested.append("table")
    if any(word in text for word in ["figure", "plot", "limit", "curve", "hepdata"]):
        suggested.append("figure_data")
        suggested.append("plotter")
    if any(word in text for word in ["equation", "formula"]):
        suggested.append("equation")
    if any(word in text for word in ["compare", "across", "coverage", "gap"]):
        suggested.append("reasoning")
    if any(word in text for word in ["hscp", "llp", "rpv", "ctau", "pgvector"]):
        suggested.append("terminologist")

    return {
        "intent": "post_publication_hep_analysis",
        "suggested_agents": list(dict.fromkeys(suggested)),
    }
