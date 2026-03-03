from __future__ import annotations
import os, datetime as dt
from typing import Any, Dict
from elasticsearch import Elasticsearch

def get_es() -> Elasticsearch | None:
    host = os.getenv("ES_HOST", "localhost")
    port = int(os.getenv("ES_PORT", "9200"))
    enabled = os.getenv("ES_ENABLED", "false").lower() == "true"
    if not enabled:
        return None
    return Elasticsearch(f"http://{host}:{port}")


from collections import defaultdict
import threading

# Thread-safe memory buffer
_MEMORY_LOGS = defaultdict(list)
_LOG_LOCK = threading.Lock()

def get_memory_logs(trace_id: str) -> list[Dict[str, Any]]:
    """Retrieve logs from memory buffer for a trace."""
    with _LOG_LOCK:
        return list(_MEMORY_LOGS.get(trace_id, []))

def clear_memory_logs(trace_id: str = None):
    """Clear logs for a trace or all logs."""
    with _LOG_LOCK:
        if trace_id:
            if trace_id in _MEMORY_LOGS:
                del _MEMORY_LOGS[trace_id]
        else:
            _MEMORY_LOGS.clear()

def log_event(index: str, doc: Dict[str, Any]) -> None:
    """Log a single event document to Elasticsearch and Memory."""
    # Ensure timestamp consistency
    ts = doc.get("timestamp") or dt.datetime.utcnow().isoformat()
    doc["@timestamp"] = ts
    doc["timestamp"] = ts # Ensure regular field exists too
    # Add basic metadata if missing
    if "env" not in doc:
            doc["env"] = os.getenv("HEP_ENV", "dev")

    # 1. Write to Memory Buffer (Primary for UI)
    trace_id = doc.get("trace_id")
    if trace_id:
        with _LOG_LOCK:
            _MEMORY_LOGS[trace_id].append(doc)

    # 2. Write to Elasticsearch (Secondary / Persistence)
    try:
        es = get_es()
        if es is not None:
            es.index(index=index, document=doc)
    except Exception as e:
        # Fallback to standard logger or print if ES fails, to avoid breaking app flow
        print(f"[ES-FAIL] Could not log to {index}: {e}")

    if "trace_id" not in doc and "trace_id" in index: # Safety check
        pass # trace_id usually passed in doc

def log_reasoning_trace(
    trace_id: str,
    question: str, 
    step: str, 
    details: Dict[str, Any],
    session_id: str = "unknown",
    agent_name: str = "ReasoningAgent",
    consistency_assessment: str = None,
    hard_stop: bool = None,
    plot_success: bool = None,
) -> None:
    """
    Log reasoning steps with flattened fields for Kibana filtering.
    
    Args:
        trace_id: Unique ID for this specific reasoning chain
        question: User query
        step: Logical step name (e.g. 'normalization', 'plotting')
        details: Complex object with full data (mapped as 'flattened' or 'object')
        session_id: Streamlit session ID
        agent_name: Name of the agent producing the log
        consistency_assessment: Scientific status (optional)
        hard_stop: Boolean flag for stops (optional)
        plot_success: Boolean flag for plotting (optional)
    """
    doc = {
        "event_type": "reasoning_trace",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "session_id": session_id,
        "question": question,
        "step": step,
        "agent": agent_name,
        "details": details, # Ideally mapped as 'flattened' in ES
    }
    
    # Promote important fields to root for easy filtering
    if consistency_assessment is not None:
        doc["consistency_assessment"] = consistency_assessment
    if hard_stop is not None:
        doc["hard_stop"] = hard_stop
    if plot_success is not None:
        doc["plot_success"] = plot_success
        
    log_event(index="hep-reasoning-traces", doc=doc)


def log_orchestrator_decision(
    trace_id: str,
    question: str,
    decision_type: str,
    decision: str,
    reasoning: str = None,
    candidates: list = None,
    selected: dict = None,
    duration_ms: float = None,
) -> None:
    """
    Log orchestrator routing and decision-making.
    
    Args:
        trace_id: Unique trace ID for the query
        question: User question
        decision_type: Type of decision (routing, agent_selection, synthesis)
        decision: The actual decision made
        reasoning: Why this decision was made
        candidates: List of options considered
        selected: The selected option details
        duration_ms: Time taken to make decision
    """
    doc = {
        "event_type": "orchestrator_decision",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "question": question,
        "decision_type": decision_type,
        "decision": decision,
        "reasoning": reasoning,
        "candidates_count": len(candidates) if candidates else 0,
        "candidates": candidates[:5] if candidates else None,  # Limit for ES
        "selected": selected,
        "duration_ms": duration_ms,
    }
    log_event(index="hep-orchestrator-logs", doc=doc)


def log_agent_execution(
    trace_id: str,
    agent_name: str,
    action: str,
    input_summary: dict = None,
    output_summary: dict = None,
    success: bool = True,
    error: str = None,
    duration_ms: float = None,
    metadata: dict = None,
) -> None:
    """
    Log individual agent execution details.
    
    Args:
        trace_id: Unique trace ID
        agent_name: Name of the agent (GraphAgent, PlotterAgent, etc.)
        action: What action was performed
        input_summary: Summary of inputs (not full data)
        output_summary: Summary of outputs
        success: Whether execution succeeded
        error: Error message if failed
        duration_ms: Execution time
        metadata: Additional context
    """
    doc = {
        "event_type": "agent_execution",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "agent": agent_name,
        "action": action,
        "input_summary": input_summary,
        "output_summary": output_summary,
        "success": success,
        "error": error,
        "duration_ms": duration_ms,
        "metadata": metadata or {},
    }
    log_event(index="hep-agent-logs", doc=doc)


def log_retrieval_result(
    trace_id: str,
    query: str,
    retrieval_type: str,  # "semantic", "lexical", "hybrid", "sql"
    results_count: int,
    top_results: list = None,
    scores: list = None,
    duration_ms: float = None,
    filters_applied: dict = None,
    observable_rejections: list = None,
) -> None:
    """
    Log retrieval operations for debugging relevance.
    
    Args:
        trace_id: Unique trace ID
        query: The search query
        retrieval_type: Type of retrieval performed
        results_count: Number of results found
        top_results: Top N result summaries
        scores: Relevance scores
        duration_ms: Search time
        filters_applied: Any filters used
        observable_rejections: List of rejected figure reasons (observable guard)
    """
    doc = {
        "event_type": "retrieval_result",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "query": query[:500],  # Truncate long queries
        "retrieval_type": retrieval_type,
        "results_count": results_count,
        "top_results": top_results[:5] if top_results else None,
        "scores": scores[:10] if scores else None,
        "duration_ms": duration_ms,
        "filters_applied": filters_applied,
        "has_results": results_count > 0,
        "observable_guard_rejections": observable_rejections[:3] if observable_rejections else None,
        "has_observable_rejections": bool(observable_rejections),
    }
    log_event(index="hep-retrieval-logs", doc=doc)


def log_llm_call(
    trace_id: str,
    model: str,
    prompt_type: str,  # "sql_generation", "answer_synthesis", "intent_classification"
    prompt_tokens: int = None,
    completion_tokens: int = None,
    duration_ms: float = None,
    success: bool = True,
    error: str = None,
    input_preview: str = None,
    output_preview: str = None,
) -> None:
    """
    Log LLM API calls for cost tracking and debugging.
    
    Args:
        trace_id: Unique trace ID
        model: Model name (qwen2.5, etc.)
        prompt_type: What the LLM was asked to do
        prompt_tokens: Input token count
        completion_tokens: Output token count
        duration_ms: API call time
        success: Whether call succeeded
        error: Error if failed
        input_preview: First N chars of input
        output_preview: First N chars of output
    """
    doc = {
        "event_type": "llm_call",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "model": model,
        "prompt_type": prompt_type,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0),
        "duration_ms": duration_ms,
        "success": success,
        "error": error,
        "input_preview": input_preview[:200] if input_preview else None,
        "output_preview": output_preview[:500] if output_preview else None,
    }
    log_event(index="hep-llm-logs", doc=doc)


def log_plot_generation(
    trace_id: str,
    figure_id: int,
    plot_type: str,
    band_mode: str = None,
    has_1sigma: bool = False,
    has_2sigma: bool = False,
    output_path: str = None,
    success: bool = True,
    error: str = None,
    duration_ms: float = None,
) -> None:
    """
    Log plot generation events.
    """
    doc = {
        "event_type": "plot_generation",
        "timestamp": dt.datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        "figure_id": figure_id,
        "plot_type": plot_type,
        "band_mode": band_mode,
        "has_1sigma": has_1sigma,
        "has_2sigma": has_2sigma,
        "output_path": output_path,
        "success": success,
        "error": error,
        "duration_ms": duration_ms,
    }
    log_event(index="hep-plot-logs", doc=doc)


def generate_trace_id() -> str:
    """Generate a unique trace ID for a query session."""
    import uuid
    return f"trace_{dt.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
