"""Streamlit UI for HEP-CoPilot (DB-backed) with a debug-first workflow.

This UI is intentionally minimal and "terminal-like":
- Provides preset questions for quick testing.
- Lets you route explicitly to an agent (or run a simple cross-agent pipeline).
- Shows debug output: selected route, executed nodes, sources, and raw JSON.
- If the best figure has bin-level data, renders a Plotly chart.

Run (recommended):
    conda run -n hep_copilot streamlit run /abs/path/to/hep_copilot/api/streamlit_app.py --server.port 8502
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import re

import pandas as pd
import streamlit as st

# Ensure imports work when running via `streamlit run ...` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.ollama_client import get_ollama_client  # noqa: E402
from database.db_manager import DatabaseManager  # noqa: E402
from graph.agent_nodes import (  # noqa: E402
    figure_agent_node,
    table_agent_node,
    terminologist_agent_node,
    text_agent_node,
)
from utils.plotly_generator import infer_hepdata_axes, plot_from_spec  # noqa: E402


st.set_page_config(page_title="HEP-CoPilot", layout="wide")

# ============================================================================
# PAGE SELECTOR (Multi-page app)
# ============================================================================
page = st.sidebar.radio(
    "📑 Sayfa Seçin",
    options=["🎓 Article Q&A Demo", "🔬 Agent Q&A (Gelişmiş)"],
    index=0  # Demo page is now default
)

st.sidebar.markdown("---")
st.sidebar.info("""
**💡 İpucu:** 
- **Article Q&A Demo**: Hazır sorular ve grafiklerle yüksek kaliteli cevaplar
- **Agent Q&A**: Serbest sorular için LLM tabanlı cevaplar
""")

if page == "🎓 Article Q&A Demo":
    # Import and render the demo page
    from api.demo_qa_page import render_demo_qa_page
    render_demo_qa_page()
    st.stop()

# ============================================================================
# MAIN AGENT Q&A PAGE
# ============================================================================
st.title("HEP-CoPilot")


PRESET_QUESTIONS: List[Dict[str, str]] = [
    {
        "label": "terminologist: MPI vs DPS (text-motivated separation)",
        "agent": "terminologist",
        "text": (
            "In the discussion of the measured cross sections, the authors distinguish between MPI effects "
            "and DPS-specific contributions. Based on the text, what observable behavior motivates treating "
            "DPS separately from standard MPI, and in which kinematic regions does this distinction become relevant?"
        ),
    },
    {
        "label": "table: Table 5 (largest deviation)",
        "agent": "table",
        "text": (
            "From Table 5, identify which Monte Carlo prediction shows the largest relative deviation from the "
            "measured cross section for Z + ≥1 jet production. Is this deviation dominated by statistical, theoretical, "
            "or missing-physics effects according to the paper?"
        ),
    },
    {
        "label": "graph: Figure 2 (DPS-sensitive Δφ region)",
        "agent": "figure",
        "text": (
            "In the Δφ(Z, j₁) distribution shown in Figure 2, which region of Δφ is most sensitive to DPS contributions, "
            "and how is this sensitivity reflected in the comparison between the DPS-specific tune and the data?"
        ),
    },
    {
        "label": "cross-agent: Table 5 + Figures 2-3 (shape vs normalization)",
        "agent": "cross",
        "text": (
            "Using the information from Table 5 and the differential distributions in Figures 2 and 3, explain why a "
            "generator can reproduce the shape of the observables while still failing to describe the absolute normalization "
            "of the cross section. What does this imply about the modeling of underlying event dynamics in the analysis?"
        ),
    },
]


def _infer_agent_from_prefix(q: str) -> Optional[str]:
    s = (q or "").strip().lower()
    for prefix, agent in [
        ("terminologist:", "terminologist"),
        ("table:", "table"),
        ("graph:", "figure"),
        ("figure:", "figure"),
        ("cross-agent:", "cross"),
    ]:
        if s.startswith(prefix):
            return agent
    return None


def _strip_prefix(q: str) -> str:
    if not q:
        return q
    return re.sub(r"^(terminologist|table|graph|figure|cross-agent)\s*:\s*", "", q.strip(), flags=re.IGNORECASE)


def _run_single_agent(*, agent: str, question: str, paper_id: Optional[int]) -> Dict[str, Any]:
    """Run one agent node and return a debug payload (terminal-like)."""
    state: Dict[str, Any] = {"user_query": {"question": question}}
    if paper_id is not None:
        state["user_query"]["paper_id"] = int(paper_id)

    executed: List[str] = []

    if agent == "text":
        executed.append("text_agent_node")
        out = text_agent_node(state)
        resp = out.get("text_agent_response")
    elif agent == "figure":
        executed.append("figure_agent_node")
        out = figure_agent_node(state)
        resp = out.get("figure_agent_response")
    elif agent == "table":
        executed.append("table_agent_node")
        out = table_agent_node(state)
        resp = out.get("table_agent_response")
    elif agent == "terminologist":
        executed.append("terminologist_agent_node")
        out = terminologist_agent_node(state)
        resp = out.get("terminologist_agent_response")
    else:
        raise ValueError(f"Unknown agent: {agent}")

    return {
        "question": question,
        "selected_agent": agent,
        "executed_nodes": executed,
        "response": resp,
    }


def _run_cross_agent(*, question: str, paper_id: Optional[int]) -> Dict[str, Any]:
    """A simple cross-agent pipeline: table + figure + (optional) synthesis."""
    executed: List[str] = []
    outputs: Dict[str, Any] = {}

    # Run TableAgent
    executed.append("table_agent_node")
    outputs["table"] = _run_single_agent(agent="table", question=question, paper_id=paper_id)["response"]

    # Run FigureAgent
    executed.append("figure_agent_node")
    outputs["figure"] = _run_single_agent(agent="figure", question=question, paper_id=paper_id)["response"]

    # Lightweight synthesis using LLM (no chain-of-thought exposed; only final answer)
    ollama = get_ollama_client()
    synthesis_prompt = f"""You are a particle physics co-scientist.

USER QUESTION:
{question}

AGENT OUTPUTS:

[TABLE AGENT]
{outputs.get('table', {}).get('answer', '')}

[FIGURE AGENT]
{outputs.get('figure', {}).get('answer', '')}

TASK:
- Combine the evidence from the agents.
- Explain why shape agreement can coexist with normalization disagreement.
- Be explicit about what part is shape (area-normalized) vs normalization (absolute).
- Keep it concise (6-10 sentences)."""

    try:
        resp = ollama.generate(model="llama3.2", prompt=synthesis_prompt, options={"temperature": 0.2})
        synth = (resp.get("response") if isinstance(resp, dict) else str(resp)) or ""
        synthesized_answer = synth.strip()
    except Exception as e:
        synthesized_answer = f"Synthesis error: {e}"

    return {
        "question": question,
        "selected_agent": "cross",
        "executed_nodes": executed + ["synthesis(llm)"] ,
        "response": {
            "agent_name": "cross_agent",
            "answer": synthesized_answer,
            "sources": {
                "table": outputs.get("table", {}).get("sources", []),
                "figure": outputs.get("figure", {}).get("sources", []),
            },
            "confidence": 0.6,
            "metadata": {"sub_agents": ["table", "figure"]},
        },
        "agent_outputs": outputs,
    }

with st.sidebar:
    st.header("Ayarlar")
    paper_id = st.number_input("paper_id", min_value=1, value=1, step=1)

    agent_mode = st.selectbox(
        "Agent",
        options=["auto", "text", "terminologist", "table", "figure", "cross"],
        index=0,
        help="auto: prefix/heuristic; cross: table+figure+synthesis",
    )

    show_debug = st.toggle("Debug çıktısını göster", value=True)
    try_generate_sql = st.toggle("(Debug) SQL üretmeyi dene", value=False)
    try_execute_sql = st.toggle("(Debug) Üretilen SQL'i çalıştır", value=False)

    enable_vision = st.toggle("Vision (llava) açık", value=(os.getenv("HEP_COPILOT_ENABLE_VISION", "0") == "1"))
    if enable_vision:
        os.environ["HEP_COPILOT_ENABLE_VISION"] = "1"
    else:
        os.environ["HEP_COPILOT_ENABLE_VISION"] = "0"

st.markdown("### Hazır sorular")
for i, item in enumerate(PRESET_QUESTIONS, 1):
    if st.button(item["label"], key=f"preset_{i}"):
        st.session_state["question"] = item["text"]
        st.session_state["agent_mode"] = item["agent"]

question = st.text_area(
    "Sorunuz",
    key="question",
    height=120,
    placeholder="Örn: graph: What does Figure 2 show?",
)

if "agent_mode" in st.session_state:
    agent_mode = st.session_state["agent_mode"]

col1, col2 = st.columns([1, 3])
with col1:
    ask = st.button("Sor", type="primary")

if ask:
    if not question.strip():
        st.warning("Lütfen bir soru yazın.")
    else:
        inferred = _infer_agent_from_prefix(question)
        q_clean = _strip_prefix(question)

        chosen = agent_mode
        if chosen == "auto":
            chosen = inferred or "text"

        with st.spinner("Çalıştırılıyor..."):
            if chosen == "cross":
                payload = _run_cross_agent(question=q_clean, paper_id=int(paper_id))
            else:
                payload = _run_single_agent(agent=chosen, question=q_clean, paper_id=int(paper_id))

        resp = payload.get("response") or {}
        answer = resp.get("answer") or ""

        st.subheader("Cevap")
        st.markdown(answer)

        # Optional: if a figure source exists and bins exist, plot it.
        # We keep it best-effort and only for single/cross figure outputs.
        try:
            db = DatabaseManager()
        except Exception:
            db = None

        def _plot_for_figure_id(fid: int, title: str):
            if db is None:
                return
            bins = db.execute_query(
                """
                SELECT x_low, x_high, x_mid, y_value, y_error
                FROM hep_bins
                WHERE figure_id = %s
                ORDER BY x_mid ASC NULLS LAST
                """,
                (fid,),
            )
            if not bins:
                return
            df = pd.DataFrame(bins)
            spec = infer_hepdata_axes(df)
            spec = type(spec)(**{**spec.__dict__, "title": title})
            fig = plot_from_spec(df, spec)
            st.subheader("Grafik")
            st.plotly_chart(fig, use_container_width=True)

        # Plot if we can find a figure_id + bin data.
        figure_sources: List[Dict[str, Any]] = []
        if chosen == "figure":
            figure_sources = resp.get("sources") or []
        elif chosen == "cross":
            figure_sources = (payload.get("agent_outputs") or {}).get("figure", {}).get("sources", []) or []

        if figure_sources:
            fid = figure_sources[0].get("figure_id")
            cap = (figure_sources[0].get("caption") or "").strip() or f"figure_id={fid}"
            if isinstance(fid, int):
                _plot_for_figure_id(fid, cap)

        if show_debug:
            with st.expander("Debug"):
                st.markdown("**Seçilen agent**")
                st.write(payload.get("selected_agent"))

                st.markdown("**Rota / Çalışan node'lar**")
                st.write(payload.get("executed_nodes") or [])

                # Optional SQL generation (best-effort)
                if try_generate_sql:
                    st.markdown("**SQL (best-effort)**")
                    sql_out = None
                    try:
                        # Normalize sources for cross-agent responses.
                        table_sources: List[Dict[str, Any]] = []
                        if chosen == "table":
                            table_sources = resp.get("sources") or []
                        elif chosen == "cross":
                            table_sources = (payload.get("agent_outputs") or {}).get("table", {}).get("sources", []) or []

                        if chosen in ("figure", "cross"):
                            # Try to generate SQL for the best figure source.
                            from agents.graph_agent import get_graph_agent

                            g = get_graph_agent()
                            if figure_sources and isinstance(figure_sources[0].get("figure_id"), int):
                                # Fetch minimal figure dict for the generator
                                fid = int(figure_sources[0]["figure_id"])
                                fig_rows = db.execute_query(
                                    "SELECT figure_id, caption, observable, metadata FROM hep_figures WHERE figure_id=%s LIMIT 1",
                                    (fid,),
                                ) if db else []
                                fig = dict(fig_rows[0]) if fig_rows else {"figure_id": fid, "caption": figure_sources[0].get("caption")}
                                sql_out = g.generate_sql_for_figure(q_clean, fig)
                        if chosen in ("table", "cross") and not sql_out:
                            from agents.table_agent import get_table_agent

                            t = get_table_agent()
                            table_meta = (table_sources or [{}])[0]
                            # Provide minimal header if present in metadata
                            sql_out = t.generate_sql_for_table(q_clean, {"label": table_meta.get("label"), "header": []})
                    except Exception as e:
                        sql_out = f"SQL generation error: {e}"

                    if sql_out:
                        st.code(sql_out, language="sql")
                        if try_execute_sql and db and isinstance(sql_out, str) and sql_out.strip().upper().startswith("SELECT"):
                            try:
                                rows = db.execute_query(sql_out)
                                st.write({"rows": len(rows)})
                                st.dataframe(rows[:50])
                            except Exception as e:
                                st.warning(f"SQL execute failed: {e}")

                st.markdown("**Ham JSON**")
                st.code(json.dumps(payload, ensure_ascii=False, indent=2), language="json")
