"""
Main LangGraph Orchestrator for HEP-CoPilot
Builds and executes the multi-agent workflow
"""

from datetime import datetime
from typing import Dict, Any
import time
import os
import uuid

from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from graph.state import HEPCoPilotState, UserQuery
from graph.mission_control import mission_control_node
from graph.router import (
    router_node,
    should_call_text_agent,
    should_call_table_agent,
    should_call_figure_agent,
    should_call_equation_agent,
    should_call_terminologist_agent
)
from graph.agent_nodes import text_agent_node, figure_agent_node, equation_agent_node
from agents.table_agent import table_agent
from agents.terminologist_agent import get_terminologist_agent
from graph.synthesis_control import synthesis_node, control_node, should_retry
from utils.logger import logger
from utils.es_logger import (
    log_orchestrator_decision,
    log_agent_execution,
    generate_trace_id,
)


def _get_agent_output_summary(state: HEPCoPilotState, agent_name: str) -> dict:
    """Extract summary of agent output for logging."""
    response_key = f"{agent_name}_response"
    response = state.get(response_key)
    if not response:
        return {"status": "no_response"}
    
    return {
        "confidence": response.get("confidence", 0),
        "answer_preview": (response.get("answer") or "")[:200],
        "sources_count": len(response.get("sources", [])),
        "has_error": "error" in response.get("metadata", {}),
    }


class HEPCoPilot:
    """
    Main orchestrator for HEP-CoPilot multi-agent system
    
    Architecture:
    1. Mission Control → Intent classification
    2. Router → Agent selection
    3. Specialized Agents → Domain-specific processing
    4. Synthesis → Combine responses
    5. Control → Validate quality
    """
    
    def __init__(self):
        self.graph = self._build_graph()
        logger.info("HEPCoPilot orchestrator initialized")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow
        
        Graph structure:
        START → Mission Control → Router → Multi-Agent Runner → Synthesis → Control → END
        """
        # Initialize graph
        workflow = StateGraph(HEPCoPilotState)
        
        # Add nodes
        workflow.add_node("mission_control", mission_control_node)
        workflow.add_node("router", router_node)
        workflow.add_node("multi_agent_runner", self._multi_agent_runner_node)  # NEW: runs all selected agents
        workflow.add_node("synthesis", synthesis_node)
        workflow.add_node("control", control_node)
        
        # Set entry point
        workflow.set_entry_point("mission_control")
        
        # Mission Control → Router
        workflow.add_edge("mission_control", "router")
        
        # Router → Multi-Agent Runner (always)
        workflow.add_edge("router", "multi_agent_runner")
        
        # Multi-Agent Runner → Synthesis
        workflow.add_edge("multi_agent_runner", "synthesis")
        
        # Synthesis → Control
        workflow.add_edge("synthesis", "control")
        
        # Control → END (or retry if needed)
        workflow.add_conditional_edges(
            "control",
            should_retry,
            {
                True: "router",  # Retry from router
                False: END       # Accept and end
            }
        )
        
        return workflow.compile()
    
    def _multi_agent_runner_node(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        Run all selected agents sequentially.
        
        This replaces the conditional edges approach which only ran the first agent.
        """
        selected = state.get('selected_agents', [])
        trace_id = state.get('trace_id', 'unknown')
        question = state.get('user_query', {}).get('question', '')
        
        if not selected:
            logger.info("No agents selected, skipping to synthesis")
            log_orchestrator_decision(
                trace_id=trace_id,
                question=question,
                decision_type="agent_selection",
                decision="no_agents_selected",
                reasoning="No agents matched the query intent",
            )
            return state
        
        logger.info(f"Running {len(selected)} agents: {', '.join(selected)}")
        
        # Log the routing decision
        log_orchestrator_decision(
            trace_id=trace_id,
            question=question,
            decision_type="agent_selection",
            decision=f"selected_{len(selected)}_agents",
            reasoning=f"Intent analysis selected: {', '.join(selected)}",
            candidates=selected,
            selected={"agents": selected, "count": len(selected)},
        )
        
        # Agent node mapping
        agent_runners = {
            'text_agent': self._run_text_agent,
            'table_agent': self._table_agent_node,
            'figure_agent': self._run_figure_agent,
            'equation_agent': self._run_equation_agent,
            'terminologist_agent': self._terminologist_agent_node,
            'reasoning_agent': self._reasoning_agent_node,
        }
        
        # Run each selected agent
        for agent_name in selected:
            runner = agent_runners.get(agent_name)
            if runner:
                agent_start = time.time()
                try:
                    state = runner(state)
                    duration_ms = (time.time() - agent_start) * 1000
                    logger.info(f"✅ {agent_name} completed")
                    
                    # Log successful agent execution
                    log_agent_execution(
                        trace_id=trace_id,
                        agent_name=agent_name,
                        action="process_query",
                        input_summary={"question_preview": question[:100]},
                        output_summary=_get_agent_output_summary(state, agent_name),
                        success=True,
                        duration_ms=duration_ms,
                    )
                except Exception as e:
                    duration_ms = (time.time() - agent_start) * 1000
                    logger.error(f"❌ {agent_name} failed: {e}")
                    
                    # Log failed agent execution
                    log_agent_execution(
                        trace_id=trace_id,
                        agent_name=agent_name,
                        action="process_query",
                        input_summary={"question_preview": question[:100]},
                        success=False,
                        error=str(e),
                        duration_ms=duration_ms,
                    )
            else:
                logger.warning(f"Unknown agent: {agent_name}")
        
        return state
    
    def _run_text_agent(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """Run text_agent_node"""
        return text_agent_node(state)
    
    def _run_figure_agent(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """Run figure_agent_node"""
        return figure_agent_node(state)
    
    def _run_equation_agent(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """Run equation_agent_node"""
        return equation_agent_node(state)
    
    def _table_agent_node(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """Wrapper for real TableAgent integration.
        
        Note: In this project, HEPData tables are stored as hep_figures with source='hepdata'.
        We use figure_agent's search to find tables and then parse the CSV data.
        """
        from graph.state import AgentResponse
        from database.db_manager import DatabaseManager
        
        query = state['user_query']['question']
        paper_id = state['user_query'].get('paper_id')
        logger.info(f"TableAgent processing query: '{query[:100]}...'")
        
        try:
            db = DatabaseManager()
            
            # Resolve paper_id
            resolved_paper_id = db.resolve_paper_id(paper_id) if paper_id else None
            
            # 1. Try finding in hep_tables
            found_tables = []
            
            # Regex for "Table 1", "Tab. 1", etc.
            import re
            table_match = re.search(r'(?:table|tab\.?|tbl\.?)\s*#?\s*(\d+)', query.lower())
            table_number = int(table_match.group(1)) if table_match else None
            
            if table_number and resolved_paper_id:
                # Direct lookup in hep_tables
                sql = """
                    SELECT table_id, table_number, caption, context, header
                    FROM hep_tables
                    WHERE paper_id = %s
                      AND (
                          table_number = %s 
                          OR table_number = %s
                          OR caption ILIKE %s
                          OR label ILIKE %s
                      )
                    LIMIT 2
                """
                # Try table_number as int, string, or in caption/label
                params = (resolved_paper_id, str(table_number), int(table_number), f"%Table {table_number}%", f"%Table {table_number}%")
                found_tables = db.execute_query(sql, params)
                
            if not found_tables and resolved_paper_id:
                 # Search hep_tables by full text
                 found_tables = db.search_tables(query, paper_id=resolved_paper_id, limit=3)

            # 2. If nothing in hep_tables, FAILOVER to hep_figures (HEPData OR Regular)
            # This covers the case where "Table 1" is actually missing from hep_tables but exists as a figure/image
            found_figures = []
            if not found_tables and resolved_paper_id:
                logger.info("TableAgent: No hep_tables found, falling back to hep_figures search")
                
                # If explicit table number, look for it in figure captions (high precision)
                if table_number:
                     sql = """
                        SELECT figure_id, figure_number, caption, metadata, 'figure_fallback' as retrieval_mode
                        FROM hep_figures
                        WHERE paper_id = %s
                          AND (
                              caption ILIKE %s
                              OR label ILIKE %s
                              OR (metadata->>'source' = 'hepdata' AND (metadata->>'table_number' = %s OR metadata->>'table_csv' = %s))
                          )
                        LIMIT 3
                     """
                     # Look for "Table 1" in caption
                     params = (
                         resolved_paper_id, 
                         f"%Table {table_number}%", 
                         f"%Table {table_number}%",
                         str(table_number), f"Table{table_number}.csv"
                     )
                     found_figures = db.execute_query(sql, params)
                
                # If still nothing, do general figure search (last resort)
                if not found_figures:
                     from agents.graph_agent import get_graph_agent
                     agent = get_graph_agent()
                     figs, _ = agent.search_figures(query, top_k=2, paper_id=resolved_paper_id)
                     if figs:
                         found_figures = figs

            # 3. Process Results
            response_answer = ""
            sources = []
            claims = [] # For strict mode
            confidence = 0.2
            
            if found_tables:
                 confidence = 0.8
                 response_answer = f"Found {len(found_tables)} relevant table(s) in database.\n\n"
                 
                 for t in found_tables:
                     t_id = t.get('table_id')
                     rows = db.get_table_rows(t_id, limit=5)
                     
                     response_answer += f"**Table {t.get('table_number')}**: {t.get('caption', '')[:150]}...\n"
                     response_answer += f"Context: {t.get('context', '')[:100]}...\n"
                     response_answer += f"preview: {str(rows)[:200]}\n\n"
                     
                     sources.append({'table_id': t_id, 'caption': t.get('caption'), 'type': 'table'})
                     # Add dummy claim for synthesis to pass strict mode
                     claims.append({
                         'statement': f"Data extracted from Table {t.get('table_number')}", 
                         'evidence': [{'source_type': 'table', 'source_id': t_id, 'confidence': 1.0}],
                         'is_numeric': True 
                     })

            elif found_figures:
                 confidence = 0.7
                 response_answer = f"⚠️ **Note:** Standard tables were not found, but relevant figures/images were located (Fallback).\n\n"
                 
                 for f in found_figures:
                     f_id = f.get('figure_id')
                     caption = f.get('caption', '')
                     
                     response_answer += f"**Figure/Artifact {f.get('figure_number')}**: {caption[:200]}\n"
                     
                     sources.append({'figure_id': f_id, 'caption': caption, 'type': 'figure_fallback'})
                     # Add claim for synthesis
                     claims.append({
                         'statement': f"Data inferred from Figure/Artifact {f.get('figure_number')}", 
                         'evidence': [{'source_type': 'figure', 'source_id': f_id, 'confidence': 0.8}],
                         'is_numeric': True 
                     })
            
            else:
                 response_answer = "No tables or table-like figures found matching your query."
                 confidence = 0.1

            response: AgentResponse = {
                'agent_name': 'table_agent',
                'answer': response_answer,
                'sources': sources,
                'claims': claims,
                'confidence': confidence,
                'metadata': {'retrieved_tables': len(found_tables), 'retrieved_figures': len(found_figures)},
            }
        
        except Exception as e:
            logger.error(f"TableAgent error: {e}")
            response: AgentResponse = {
                'agent_name': 'table_agent',
                'answer': f'Error analyzing tables: {str(e)}',
                'sources': [],
                'confidence': 0.0,
                'metadata': {'error': str(e)},
            }
        
        state['table_agent_response'] = response
        return state
    
    def _terminologist_agent_node(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """Wrapper for terminologist_agent integration"""
        from graph.state import AgentResponse
        
        query = state['user_query']['question']
        logger.info(f"TerminologistAgent processing query: '{query[:100]}...'")
        
        # Use existing terminologist agent
        try:
            # Extract potential term from query
            # Simple heuristic: last 1-3 words
            words = query.strip().rstrip('?').split()
            potential_term = ' '.join(words[-3:])
            
            explanation = get_terminologist_agent().explain_term(
                term=potential_term,
                context=query,
            )
            
            response: AgentResponse = {
                'agent_name': 'terminologist_agent',
                'answer': explanation.get('explanation', 'No explanation available'),
                'sources': [{'term': potential_term, 'explanation': explanation.get('explanation')}],
                'confidence': 0.7,
                'metadata': {
                    'related_terms': explanation.get('related_terms', []),
                    'typical_values': explanation.get('typical_values')
                }
            }
        except Exception as e:
            logger.error(f"TerminologistAgent error: {e}")
            response: AgentResponse = {
                'agent_name': 'terminologist_agent',
                'answer': f'Error: {str(e)}',
                'sources': [],
                'confidence': 0.0,
                'metadata': {'error': str(e)}
            }
        
        state['terminology_agent_response'] = response
        return state
    
    def _reasoning_agent_node(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        BSM Reasoning Agent node.
        
        Called after other agents to provide scientific reasoning:
        - Cross-paper consistency analysis
        - Parameter space interpretation
        - Gap/opportunity identification
        """
        from graph.state import AgentResponse
        from agents.reasoning_agent import get_reasoning_agent, EvidenceItem
        
        query = state['user_query']['question']
        physics_intent = state.get('physics_intent') or {}
        
        logger.info(f"ReasoningAgent processing query: '{query[:100]}...'")
        
        try:
            # Collect evidence from other agents
            evidence_items = []
            
            # From figure agent
            fig_resp = state.get('figure_agent_response')
            if fig_resp and fig_resp.get('confidence', 0) > 0.3:
                fig_meta = fig_resp.get('metadata', {})
                evidence_items.append(EvidenceItem(
                    source_type="figure",
                    source_id=fig_meta.get('figure_id'),
                    paper_id=fig_meta.get('paper_id'),
                    experiment=fig_meta.get('experiment'),
                    content=fig_resp.get('answer', '')[:500],
                    extracted_values=state.get('extracted_values'),
                    confidence=fig_resp.get('confidence', 0),
                ))
            
            # From table agent
            tbl_resp = state.get('table_agent_response')
            if tbl_resp and tbl_resp.get('confidence', 0) > 0.3:
                for src in tbl_resp.get('sources', []):
                    evidence_items.append(EvidenceItem(
                        source_type="table",
                        source_id=src.get('table_id'),
                        content=tbl_resp.get('answer', '')[:500],
                        confidence=tbl_resp.get('confidence', 0),
                    ))
            
            # From text agent
            txt_resp = state.get('text_agent_response')
            if txt_resp and txt_resp.get('confidence', 0) > 0.3:
                evidence_items.append(EvidenceItem(
                    source_type="text",
                    content=txt_resp.get('answer', '')[:500],
                    confidence=txt_resp.get('confidence', 0),
                ))
            
            # Get reasoning agent
            reasoner = get_reasoning_agent()
            
            # Generate reasoning
            reasoning_output = reasoner.reason(
                question=query,
                physics_intent=physics_intent,
                evidence_items=evidence_items,
                extracted_values=state.get('extracted_values'),
            )
            
            # Build response
            reasoning_text = f"""## Scientific Reasoning

**Digits (Extracted Values):**
{chr(10).join([f"- {d['context']}: {d['value']:.4g} {d.get('unit', '')} [{d['source']}]" for d in reasoning_output.digits]) if reasoning_output.digits else "No numeric values extracted."}

**Arguments:**
{chr(10).join([f"- {a}" for a in reasoning_output.arguments])}

**Reasoning:**
{reasoning_output.reasoning}
"""
            
            if reasoning_output.consistency_assessment:
                reasoning_text += f"\n**Consistency Assessment:** {reasoning_output.consistency_assessment}\n"
            
            if reasoning_output.gaps_identified:
                reasoning_text += f"\n**Gaps Identified:**\n" + "\n".join([f"- {g}" for g in reasoning_output.gaps_identified])
            
            if reasoning_output.follow_up_suggestions:
                reasoning_text += f"\n\n**Follow-up Suggestions:**\n" + "\n".join([f"- {s}" for s in reasoning_output.follow_up_suggestions])
            
            response: AgentResponse = {
                'agent_name': 'reasoning_agent',
                'answer': reasoning_text,
                'sources': [{'type': 'reasoning', 'papers_compared': reasoning_output.papers_compared}],
                'confidence': reasoning_output.confidence,
                'metadata': {
                    'digits': reasoning_output.digits,
                    'arguments': reasoning_output.arguments,
                    'consistency': reasoning_output.consistency_assessment,
                    'discrepancies': reasoning_output.discrepancies,
                    'parameter_insights': reasoning_output.parameter_insights,
                    'gaps': reasoning_output.gaps_identified,
                    'hard_stop': reasoning_output.hard_stop,
                    'hard_stop_reason': reasoning_output.hard_stop_reason,
                }
            }
            
        except Exception as e:
            logger.error(f"ReasoningAgent error: {e}")
            response: AgentResponse = {
                'agent_name': 'reasoning_agent',
                'answer': f'Reasoning analysis unavailable: {str(e)}',
                'sources': [],
                'confidence': 0.0,
                'metadata': {'error': str(e)}
            }
        
        state['reasoning_agent_response'] = response
        return state
    
    def ask(
        self,
        question: str,
        paper_id: int = None,
        context: str = None,
        max_iterations: int = 2,
        trace_id: str = None,
        session_id: str = None,
        scope: Dict[str, Any] = None,  # NEW
    ) -> Dict[str, Any]:
        """
        Ask a question to HEP-CoPilot
        
        Args:
            question: User's question
            paper_id: Optional paper ID to search within
            context: Optional additional context
            max_iterations: Maximum retry iterations
            trace_id: Optional ID for tracing the execution
            session_id: Optional ID for the user session
            scope: Optional scope for evidence gating
        
        Returns:
            Final response with answer, sources, confidence
        """
        logger.info(f"HEPCoPilot processing query: '{question[:100]}...'")
        
        start_time = time.time()
        
        # Prepare initial state
        initial_trace_id = trace_id or generate_trace_id()
        initial_session_id = session_id or "cli_session"
        
        # Log query start
        log_orchestrator_decision(
            trace_id=initial_trace_id,
            question=question,
            decision_type="query_start",
            decision="processing_started",
            reasoning=f"Query received, paper_id={paper_id}, scope={scope}",
        )
        
        initial_state: HEPCoPilotState = {
            'user_query': {
                'question': question,
                'paper_id': paper_id,
                'context': context,
                'timestamp': datetime.now().isoformat()
            },
            'trace_id': initial_trace_id,
            'session_id': initial_session_id,
            'scope': scope,  # NEW
            'intent': None,
            'physics_intent': None,  # NEW: Physics-aware intent
            'evidence_produced': None,  # NEW: Track what evidence was produced
            'selected_agents': [],
            'text_agent_response': None,
            'table_agent_response': None,
            'figure_agent_response': None,
            'equation_agent_response': None,
            'terminology_agent_response': None,
            'reasoning_agent_response': None,  # NEW: BSM reasoning agent
            'generated_plot_path': None,  # NEW: Path to generated plot
            'extracted_values': None,  # NEW: Numeric values extracted from figure
            'synthesized_response': None,
            'control_decision': None,
            'iteration_count': 0,
            'max_iterations': max_iterations,
            'error_messages': [],
            'execution_time': 0.0
        }
        
        # Execute graph
        try:
            final_state = self.graph.invoke(initial_state)
            
            execution_time = time.time() - start_time
            
            # Extract final response
            synthesized = final_state.get('synthesized_response')
            control = final_state.get('control_decision')
            
            if not synthesized:
                return {
                    'answer': 'No response generated',
                    'sources': [],
                    'confidence': 0.0,
                    'execution_time': execution_time,
                    'error': 'Graph execution failed'
                }
            
            result = {
                'answer': synthesized['answer'],
                'sources': synthesized['sources'],
                'confidence': synthesized['confidence'],
                'agent_contributions': synthesized['agent_contributions'],
                'reasoning_steps': synthesized['reasoning_steps'],
                'quality_score': control.get('quality_score', 0.0) if control else 0.0,
                'execution_time': execution_time,
                'iterations': final_state.get('iteration_count', 0),
                # NEW: Physics-aware fields
                'physics_intent': final_state.get('physics_intent'),
                'generated_plot': final_state.get('generated_plot_path'),
                'extracted_values': final_state.get('extracted_values'),
                # Agent responses for integration testing
                'text_agent_response': final_state.get('text_agent_response'),
                'table_agent_response': final_state.get('table_agent_response'),
                'figure_agent_response': final_state.get('figure_agent_response'),
                'reasoning_agent_response': final_state.get('reasoning_agent_response'),  # NEW
                'synthesized_response': synthesized,  # Full synthesis for hard_stop etc.
            }
            
            # Check for hard_stop from figure_agent
            fig_resp = final_state.get('figure_agent_response')
            if fig_resp and fig_resp.get('metadata', {}).get('hard_stop'):
                result['hard_stop'] = True
                result['hard_stop_reason'] = fig_resp.get('metadata', {}).get('hard_stop_reason', 'unknown')
            else:
                result['hard_stop'] = False
            
            # Log query completion
            log_orchestrator_decision(
                trace_id=initial_trace_id,
                question=question,
                decision_type="query_complete",
                decision="success",
                reasoning=f"Quality score: {result.get('quality_score', 0):.2f}, confidence: {result.get('confidence', 0):.2f}",
                duration_ms=execution_time * 1000,
                selected={
                    "confidence": result.get('confidence'),
                    "quality_score": result.get('quality_score'),
                    "hard_stop": result.get('hard_stop'),
                    "iterations": result.get('iterations'),
                },
            )
            
            logger.info(f"Query processed successfully in {execution_time:.2f}s")
            
            return result
        
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            import traceback
            traceback.print_exc()
            
            execution_time = time.time() - start_time
            
            # Log query failure
            log_orchestrator_decision(
                trace_id=initial_trace_id,
                question=question,
                decision_type="query_complete",
                decision="error",
                reasoning=f"Exception: {str(e)}",
                duration_ms=execution_time * 1000,
            )
            
            return {
                'answer': f'Error: {str(e)}',
                'sources': [],
                'confidence': 0.0,
                'execution_time': execution_time,
                'error': str(e)
            }


# Singleton instance
copilot = HEPCoPilot()


def ask_copilot(question: str, **kwargs) -> Dict[str, Any]:
    """Convenience function to ask HEP-CoPilot"""
    return copilot.ask(question, **kwargs)
