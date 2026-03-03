import streamlit as st
import json
import time
import os
import uuid
from datetime import datetime
from elasticsearch import Elasticsearch
from graph.orchestrator import HEPCoPilot

# Page Config
st.set_page_config(page_title="HEP-CoPilot Scientific Core", layout="wide", page_icon="⚛️")

# Initialize ES (Read Only for Viewer)
def get_es():
    try:
        es = Elasticsearch(f"http://{os.getenv('ES_HOST', 'localhost')}:{os.getenv('ES_PORT', '9200')}")
        if es.ping(): return es
    except: return None
    return None

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "current_trace_id" not in st.session_state:
    st.session_state.current_trace_id = None

# Sidebar
st.sidebar.title("⚛️ HEP-CoPilot")
st.sidebar.markdown(f"**Session ID:** `{st.session_state.session_id}`")

# Strict Mode Toggle
strict_mode = st.sidebar.checkbox("Strict Mode (No Hallucination)", value=True, help="Requires citations for every claim.")

# Scenario Loader
with open("demo_scenarios.json", "r") as f:
    scenarios = json.load(f)

selected_scenario = st.sidebar.selectbox(
    "Load Demo Scenario", 
    ["Select..."] + [s["name"] for s in scenarios]
)

if selected_scenario != "Select...":
    sc = next(s for s in scenarios if s["name"] == selected_scenario)
    if st.sidebar.button("Run Scenario"):
        # Auto-inject and run
        st.session_state.messages = [] # Reset chat
        st.session_state.current_trace_id = None
        st.session_state.auto_run_question = sc["question"]
    else:
        st.session_state.auto_run_question = None

# Main Layout: 4 Tabs
st.title("HEP-CoPilot Scientific Analysis")

tab_a, tab_b, tab_c, tab_d = st.tabs([
    "Section A: Article 1", 
    "Section B: Article 2", 
    "Section C: Article 3", 
    "Section D: Cross-paper"
])

current_scope = {}
active_tab = "A"

# Determine scope based on active tab (Streamlit re-runs script top-to-bottom, 
# so we rely on where the user input comes from)
# NOTE: In Streamlit, we can't easily detect which tab is "active" without putting input widgets inside them.
# So we will put the chat interface INSIDE the tabs or use a single chat that respects a dropdown.
# The requirement says "Add 4 top-level sections/tabs... In sections A/B/C... must only use corresponding paper".
# To make this work cleanly in Streamlit, independent chat history per tab is hard.
# Instead, we will render the SAME chat UI in each tab but with different context injection.

# Actually, the user wants "Asking a question in Article-2 tab never cites...".
# This implies separate contexts or just setting the scope for the NEXT question.

def render_chat_interface(scope_label: str, allowed_papers: list, mode: str):
    col_chat, col_logs = st.columns([1.2, 0.8])
    
    with col_chat:
        st.subheader(f"Scope: {scope_label}")
        
        # Display History (Global or Scoped? Assuming global for simplicity but clear indication of used scope)
        # Better: keep history but annotate it? Or just clear it?
        # User requirement: "Asking a question in Article-2 tab..."
        
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "scope_used" in msg:
                    st.caption(f"Context: {msg['scope_used']}")

        # Input
        user_input = st.chat_input(f"Ask about {scope_label}...", key=f"input_{mode}")
        
        # Auto-run handling
        auto_question = st.session_state.get("auto_run_question")
        final_input = None
        
        if auto_question:
             final_input = auto_question
             st.session_state.auto_run_question = None
        elif user_input:
             final_input = user_input
             
        if final_input:
            # User Message
            st.session_state.messages.append({
                "role": "user", 
                "content": final_input,
                "scope_used": scope_label
            })
            st.rerun()

    # If there is a new message to process (last one is user)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        # Processing Block
        last_msg = st.session_state.messages[-1]
        question = last_msg["content"]
        
        # We need to render the processing status in the right tab
        # But st.chat_input triggers a rerun. We need to identify WHICH tab triggered it.
        # The 'key' in chat_input helps. 
        # But wait, logic: processing happens after rerun.
        
        # We process ONLY if we haven't processed this message yet.
        # For simplicity, we assume we process immediately after user input.
        # But we need to know the scope. The scope comes from which input was used.
        pass # Logic handled below outside the function to avoid duplicate rendering

# UI Logic
# We need to know which tab was used.
# Streamlit hack: check which input widget has value? 
# chat_input clears on submit.
# We will use st.session_state to track which scope initiated the request 


# Helper: Resolve Paper IDs
@st.cache_resource
def get_paper_mapping():
    """Resolve arxiv_id to paper_id mapping from DB."""
    from database.db_manager import DatabaseManager
    mapping = {}
    try:
        db = DatabaseManager()
        print("\n[Sanity Check] Resolving Paper IDs & Artifacts:")
        with db.get_cursor() as cur:
             cur.execute("SELECT paper_id, arxiv_id, title FROM papers")
             rows = cur.fetchall()
             for r in rows:
                 pid = r['paper_id']
                 aid = str(r['arxiv_id']).strip().lower()
                 
                 # Count artifacts locally for log transparency
                 cur.execute("SELECT COUNT(*) as c FROM hep_tables WHERE paper_id = %s", (pid,))
                 n_tables = cur.fetchone()['c']
                 cur.execute("SELECT COUNT(*) as c FROM hep_figures WHERE paper_id = %s", (pid,))
                 n_figures = cur.fetchone()['c']
                 
                 print(f"  - Paper {pid}: {aid} | Tables: {n_tables}, Figures: {n_figures}")
                 
                 mapping[aid] = pid
    except Exception as e:
        print(f"Mapping failed: {e}")
    return mapping

# Mapping Configuration (User Requirement)
# We map the Tab Name to the User's Known ArXiv ID AND the DB's actual ID
# If DB has 'article1', we map '2409.10806' -> 'article1' logic? 
# No, we map Tab -> Expected Arxiv -> Resolved ID
PAPER_MAPPING_CONFIG = {
    "Article 1 Only": {"arxiv_user": "2409.10806", "db_alias": "article1"},
    "Article 2 Only": {"arxiv_user": "2410.09164", "db_alias": "article2"},
    "Article 3 Only": {"arxiv_user": "2506.08825", "db_alias": "article3"},
}

mapping_db = get_paper_mapping()
# Reconcile
resolved_map = {}
for tab, cfg in PAPER_MAPPING_CONFIG.items():
    # Try finding by db_alias first (what is actually in DB)
    pid = mapping_db.get(cfg["db_alias"])
    if not pid:
         # Try by arxiv_user
         pid = mapping_db.get(cfg["arxiv_user"])
    
    resolved_map[tab] = pid

col_main, col_obs = st.columns([1.5, 1])

with col_main:
    # Tab selection
    selected_tab = st.radio("Select Context Range:", 
        ["Article 1 Only", "Article 2 Only", "Article 3 Only", "Cross-Paper (Mixed)"],
        horizontal=True
    )
    
    # Resolve Scope
    scope = {}
    active_scope_name = "Unknown"
    
    if selected_tab in resolved_map:
        pid = resolved_map[selected_tab]
        if pid:
            scope = {"mode": "paper_fixed", "allowed_paper_ids": [pid]}
            active_scope_name = f"{selected_tab} (ID: {pid})"
        else:
             st.error(f"❌ Could not resolve paper ID for {selected_tab}. Check database ingestion.")
             scope = {"mode": "paper_fixed", "allowed_paper_ids": []} # Empty scope
             active_scope_name = f"{selected_tab} (Unresolved)"
    else:
        # Cross paper: Use all resolved IDs
        all_ids = [v for v in resolved_map.values() if v]
        scope = {"mode": "cross_paper", "allowed_paper_ids": all_ids}
        active_scope_name = f"Cross-Paper (IDs: {all_ids})"

    # Sanity Panel (Sidebar)
    with st.sidebar.expander("🛠️ Scope Sanity Check", expanded=False):
        st.caption("Active Paper Mapping:")
        for tab, pid in resolved_map.items():
            status = f"✅ {pid}" if pid else "❌ Missing"
            st.text(f"{tab}: {status}") 
        
        st.caption("Current Scope:")
        st.json(scope)

    # Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("image"):
                st.image(msg["image"])
    
    # Input
    user_input = st.chat_input(f"Ask a question in {active_scope_name} scope...")
    
    # Check for auto-run
    if st.session_state.get("auto_run_question"):
        user_input = st.session_state.auto_run_question
        st.session_state.auto_run_question = None

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
            
        # Processing
        trace_id = str(uuid.uuid4())
        st.session_state.current_trace_id = trace_id
        
        with st.chat_message("assistant"):
            status_container = st.empty()
            status_container.markdown(f"*Initializing agent in {active_scope_name} mode...*")
            
            # Use singleton orchestrator via convenience function
            from graph.orchestrator import ask_copilot
            
            try:
                # Add strict mode to context or config? 
                # For now just passing scope. Strict mode can be part of scope?
                # Or we pass it in context string for now?
                # Better: Add to scope dict
                scope["strict_mode"] = strict_mode
                
                response = ask_copilot(
                    question=user_input, 
                    trace_id=trace_id,
                    session_id=st.session_state.session_id,
                    scope=scope
                )
                
                status_container.empty()
                
                # Render Answer
                answer = response.get("answer", "No answer generated.")
                st.markdown(answer)
                
                # Render Plot
                gen_plot = response.get("generated_plot")
                if gen_plot:
                    st.image(gen_plot, caption="Synthesized Plot")
                    
                # ─────────────────────────────────────────────────────────────
                # Evidence Summary Panel
                # ─────────────────────────────────────────────────────────────
                claims = response.get("claims", [])
                if claims:
                    with st.expander("🔍 Evidence Verification Verification Panel", expanded=True):
                        st.caption(f"Verified {len(claims)} claim(s) used in this answer.")
                        
                        # Prepare table data
                        evidence_data = []
                        for c in claims:
                            ev_list = c.get('evidence', [])
                            ev_source = "None"
                            ev_conf = 0.0
                            if ev_list:
                                ev_source = f"{ev_list[0].get('source_type')} {ev_list[0].get('source_id')}"
                                ev_conf = ev_list[0].get('confidence', 0.0)
                            
                            evidence_data.append({
                                "Claim": c.get('statement'),
                                "Limit/Numeric": "✅" if (c.get('is_numeric') or c.get('is_limit')) else "",
                                "Source": ev_source,
                                "Confidence": f"{ev_conf:.2f}"
                            })
                        
                        st.dataframe(
                            evidence_data,
                            column_config={
                                "Claim": st.column_config.TextColumn("Claim", width="large"),
                                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                            },
                            use_container_width=True,
                            hide_index=True
                        )

                # Store history
                msg_data = {
                    "role": "assistant", 
                    "content": answer, 
                    "image": gen_plot,
                    "scope_used": active_scope_name,
                    "claims": claims  # Store claims for history persistence if we want to re-render
                }
                st.session_state.messages.append(msg_data)
                
            except Exception as e:
                import traceback
                error_msg = f"System Error: {str(e)}"
                status_container.error(error_msg)
                st.error(traceback.format_exc())
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Observability Panel (Right Side)
with col_obs:
    st.header("Observability & Trace")
    
    from utils.es_logger import get_memory_logs
    
    trace_id = st.session_state.current_trace_id
    
    # If the user is viewing history, we might want to see trace of the LAST message?
    # For now, just current trace ID driven by new request.
    
    if not trace_id:
        st.info("Waiting for query execution...")
    else:
        st.success(f"Trace ID: {trace_id}")
        
        # Poll logs (auto-refresh? Streamlit runs top-down, so it only updates on interaction/rerun)
        # We can add a refresh button
        if st.button("Refresh Logs"):
            st.rerun()

        logs = get_memory_logs(trace_id)
        
        # Display as a scalable log feed
        log_container = st.container(height=600)
        with log_container:
            for log in logs:
                event_type = log.get("event_type", "unknown")
                timestamp = log.get("timestamp", "")[11:19] # HH:MM:SS
                
                if event_type == "orchestrator_decision":
                    decision = log.get('decision', '')
                    icon = "🧠" if "processing" in decision else "➡️"
                    st.caption(f"{timestamp} {icon} **Orchestrator**: {log.get('decision_type')} -> {decision}")
                    if log.get("reasoning"):
                        st.text(f"  {log.get('reasoning')}")
                        
                elif event_type == "agent_execution":
                    agent = log.get('agent')
                    success = log.get('success')
                    icon = "✅" if success else "❌"
                    st.markdown(f"{timestamp} {icon} **{agent}**: {log.get('action')}")
                    if not success:
                        st.error(log.get('error'))
                    if log.get('output_summary'):
                        with st.expander("Output"):
                            st.json(log['output_summary'])
                            
                elif event_type == "reasoning_trace":
                    step = log.get("step")
                    st.markdown(f"{timestamp} ⚡ **Reasoning**: {step}")
                    if log.get("details"):
                        st.json(log["details"])
                        
                else:
                    st.caption(f"{timestamp} ℹ️ {event_type}")

        # Download Trace Bundle
        st.download_button(
            label="💾 Download Trace Bundle",
            data=json.dumps(logs, indent=2),
            file_name=f"trace_{trace_id}.json",
            mime="application/json"
        )
