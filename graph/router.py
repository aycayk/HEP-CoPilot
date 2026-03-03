"""
Router Agent - Determines which specialized agents to invoke
Second node in LangGraph: routes query to appropriate agents based on intent
"""

from typing import List, Dict, Any

from graph.state import HEPCoPilotState
from utils.logger import logger


class RouterAgent:
    """
    Router: Agent selection and invocation strategy
    
    Takes Mission Control's intent classification and decides:
    - Which agents to invoke
    - In what order
    - Whether to run in parallel or sequence
    """
    
    def __init__(self):
        logger.info("RouterAgent initialized")
    
    def route_query(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        Route query to appropriate agents
        
        Args:
            state: Current graph state with intent
        
        Returns:
            Updated state with selected_agents list
        """
        intent = state.get('intent')
        query = state.get('user_query', {}).get('question', '')
        
        if not intent:
            logger.warning("No intent found, defaulting to text_agent")
            state['selected_agents'] = ['text_agent']
            return state
        
        intent_type = intent['intent']
        suggested = intent['suggested_agents']
        confidence = intent['confidence']
        
        logger.info(f"Routing query with intent: {intent_type}")
        
        # Routing logic based on intent
        scope = state.get('scope')
        selected_agents = self._select_agents(intent_type, suggested, confidence, query, scope)
        
        state['selected_agents'] = selected_agents
        
        logger.info(f"Selected agents: {', '.join(selected_agents)}")
        
        return state
    
    def _select_agents(
        self,
        intent_type: str,
        suggested: List[str],
        confidence: float,
        query: str = "",
        scope: Dict[str, Any] = None  # NEW
    ) -> List[str]:
        """
        Select agents based on intent and confidence
        
        Args:
            intent_type: Classified intent
            suggested: Agents suggested by Mission Control
            confidence: Classification confidence
            query: User query text for reasoning detection
            scope: Scope configuration
        
        Returns:
            List of agent names to invoke
        """
        # Check for cross-paper or reasoning-heavy queries
        query_lower = query.lower()
        
        # Keywords that trigger reasoning_agent
        REASONING_TRIGGERS = [
            'consistent', 'compare', 'comparison', 'cross-paper', 'cross paper',
            'cms and atlas', 'atlas and cms', 'different experiments',
            'gaps', 'gap in', 'not covered', 'uncovered', 'missing',
            'parameter space', 'unexplored', 'follow-up', 'future',
            'tension', 'agree', 'disagree', 'discrepancy',
            # Additional triggers for suggestion/recommendation queries
            'new searches', 'valuable', 'would be most', 'should prioritize',
            'current limits', 'based on', 'recommend', 'suggest',
        ]
        
        needs_reasoning = any(trigger in query_lower for trigger in REASONING_TRIGGERS)
        
        # [SCOPE ENFORCEMENT]
        # In paper_fixed mode, we disable cross-paper reasoning triggers unless explicitly required for SINGLE paper reasoning
        if scope and scope.get("mode") == "paper_fixed":
            # If query asks for comparison but we are in fixed mode, we might still allow reasoning 
            # but the reasoning agent must know it's single paper.
            # However, logic below appends 'reasoning_agent' if needs_reasoning is True.
            # We keep it, but relying on ReasoningAgent to see the single paper scope.
            pass
        
        # High confidence: use suggested agents
        if confidence >= 0.8:
            agents = suggested[:3]  # Max 3 agents
        # Medium confidence: add backup agents
        elif confidence >= 0.5:
            # Intent-specific routing
            routing_map = {
                'text_understanding': ['text_agent'],
                'table_query': ['table_agent', 'text_agent'],
                'figure_interpretation': ['figure_agent', 'text_agent'],
                'equation_analysis': ['equation_agent', 'text_agent'],
                'terminology_explanation': ['terminologist_agent', 'text_agent'],
                'cross_reference': ['text_agent', 'reasoning_agent'],
                'comparison': ['table_agent', 'text_agent', 'figure_agent', 'reasoning_agent'],
                'general_qa': ['text_agent', 'terminologist_agent']
            }
            
            default_agents = routing_map.get(intent_type, suggested)
            
            # Combine suggested + defaults (deduplicate)
            combined = []
            for agent in suggested + default_agents:
                if agent not in combined:
                    combined.append(agent)
            
            agents = combined[:3]
        # Low confidence: use comprehensive approach
        else:
            agents = ['text_agent', 'terminologist_agent']
        
        # Add reasoning_agent if query needs cross-paper reasoning
        if needs_reasoning and 'reasoning_agent' not in agents:
            agents.append('reasoning_agent')
            
        # [STRICT MODE]
        # In strict mode, always include table/figure agents if there's any chance of data need
        if scope and scope.get("strict_mode"):
             if 'figure_agent' not in agents and ('limit' in query_lower or 'plot' in query_lower or 'figure' in query_lower):
                 agents.append('figure_agent')
             if 'table_agent' not in agents and ('table' in query_lower or 'value' in query_lower):
                 agents.append('table_agent')
        
        return agents[:4]  # Max 4 agents when reasoning included
    
    def should_invoke_agent(self, state: HEPCoPilotState, agent_name: str) -> bool:
        """
        Check if a specific agent should be invoked
        
        Args:
            state: Current graph state
            agent_name: Name of agent to check
        
        Returns:
            True if agent should be invoked
        """
        selected = state.get('selected_agents', [])
        return agent_name in selected


# Singleton instance
router = RouterAgent()


def router_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """LangGraph node function for Router"""
    return router.route_query(state)


# Conditional edge functions for LangGraph
def should_call_text_agent(state: HEPCoPilotState) -> bool:
    """Check if text_agent should be called"""
    return router.should_invoke_agent(state, 'text_agent')


def should_call_table_agent(state: HEPCoPilotState) -> bool:
    """Check if table_agent should be called"""
    return router.should_invoke_agent(state, 'table_agent')


def should_call_figure_agent(state: HEPCoPilotState) -> bool:
    """Check if figure_agent should be called"""
    return router.should_invoke_agent(state, 'figure_agent')


def should_call_equation_agent(state: HEPCoPilotState) -> bool:
    """Check if equation_agent should be called"""
    return router.should_invoke_agent(state, 'equation_agent')


def should_call_terminologist_agent(state: HEPCoPilotState) -> bool:
    """Check if terminologist_agent should be called"""
    return router.should_invoke_agent(state, 'terminologist_agent')
