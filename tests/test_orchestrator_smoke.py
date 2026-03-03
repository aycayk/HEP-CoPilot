def test_orchestrator_smoke(monkeypatch):
    # Import module first (singletons are disabled via conftest env var)
    import graph.orchestrator as orch

    def _mission_control_node(state):
        state["intent"] = {"intent": "text", "confidence": 0.9, "subtasks": []}
        return state

    def _router_node(state):
        state["selected_agents"] = ["text_agent"]
        return state

    def _text_agent_node(state):
        state["text_agent_response"] = {
            "agent_name": "text_agent",
            "answer": "ok",
            "sources": [],
            "confidence": 0.9,
            "metadata": {},
        }
        return state

    def _synthesis_node(state):
        state["synthesized_response"] = {
            "answer": state.get("text_agent_response", {}).get("answer", ""),
            "sources": [],
            "confidence": 0.9,
            "agent_contributions": {"text_agent": "ok"},
            "reasoning_steps": [],
        }
        return state

    def _control_node(state):
        state["control_decision"] = {"quality_score": 0.9, "should_retry": False}
        state["iteration_count"] = state.get("iteration_count", 0)
        return state

    def _should_retry(state):
        return False

    # Monkeypatch nodes used by HEPCoPilot._build_graph
    monkeypatch.setattr(orch, "mission_control_node", _mission_control_node)
    monkeypatch.setattr(orch, "router_node", _router_node)
    monkeypatch.setattr(orch, "text_agent_node", _text_agent_node)
    monkeypatch.setattr(orch, "figure_agent_node", lambda s: s)
    monkeypatch.setattr(orch, "equation_agent_node", lambda s: s)
    monkeypatch.setattr(orch, "synthesis_node", _synthesis_node)
    monkeypatch.setattr(orch, "control_node", _control_node)
    monkeypatch.setattr(orch, "should_retry", _should_retry)

    app = orch.HEPCoPilot()
    out = app.ask("hello", paper_id=None, context=None, max_iterations=1)

    assert out["answer"] == "ok"
    assert out["confidence"] == 0.9
