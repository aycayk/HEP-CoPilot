"""Streamlit entry point for the HEP-CoPilot research prototype."""

from __future__ import annotations

import streamlit as st

from graph.orchestrator import HEPCoPilot


st.set_page_config(page_title="HEP-CoPilot", layout="wide")

st.title("HEP-CoPilot")
st.caption(
    "Research prototype for retrieval-augmented, multi-agent analysis of published "
    "high-energy physics searches."
)

st.sidebar.header("Scope")
scope = st.sidebar.selectbox(
    "Case study",
    [
        "Cross-paper comparison",
        "CMS HSCP analysis",
        "CMS displaced-jet LLP analysis",
        "CMS top-squark analysis",
    ],
)

question = st.text_area(
    "Question",
    value="Compare the public HEPData evidence used for the HSCP and displaced-jet LLP searches.",
    height=120,
)

if st.button("Run analysis"):
    scoped_question = f"{scope}: {question}"
    response = HEPCoPilot().answer(scoped_question)

    st.subheader("Answer")
    st.write(response.get("answer") or "No local evidence corpus was provided for this service-free demo.")

    st.subheader("Selected Agents")
    st.write(", ".join(response.get("selected_agents", [])))

    st.subheader("Control Check")
    st.json(response.get("control", {}))

st.divider()
st.markdown(
    "This interface does not reinterpret raw collision data and does not replace "
    "CMS or ATLAS statistical analyses. Full local execution may require "
    "PostgreSQL/pgvector, HEPData CSV inputs, and Ollama."
)
