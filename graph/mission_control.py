"""
Mission Control Agent - Intent Classification with Physics-Aware Routing
First node in LangGraph: determines user's intent, parses physics semantics,
and enforces evidence requirements.
"""

from typing import Dict, Any, List
from datetime import datetime

from graph.state import HEPCoPilotState, IntentClassification, PhysicsIntentData
from utils.llm_json import ollama_generate_json
from utils.logger import logger
from utils.physics_intent import parse_physics_intent, PhysicsIntent


class MissionControlAgent:
    """
    Mission Control: Query intent classification with physics-aware routing.
    
    Analyzes user query and determines:
    - What type of question is this? (legacy intent)
    - What physics observable is being asked about? (new physics intent)
    - What evidence is required? (figure/table/text)
    - Which agents should handle it?
    
    CRITICAL: For graph-based questions, figure_agent is MANDATORY.
    """
    
    def __init__(self):
        logger.info("MissionControlAgent initialized (physics-aware routing enabled)")
    
    def classify_intent(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        Classify user query intent with physics-aware evidence routing.
        
        This method:
        1. Parses physics-semantic intent (observable, parameters, evidence needs)
        2. Calls LLM for natural language intent classification
        3. Merges both into final routing decision
        4. ENFORCES figure requirement for graph-based questions
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with intent + physics_intent
        """
        query = state['user_query']['question']
        context = state['user_query'].get('context', '')
        
        logger.info(f"Mission Control analyzing query: '{query[:100]}...'")
        
        # ─────────────────────────────────────────────────────────────────
        # 1. Physics-semantic intent parsing (deterministic, rule-based)
        # ─────────────────────────────────────────────────────────────────
        physics_intent = parse_physics_intent(query)
        
        logger.info(f"Physics intent: observable={physics_intent.observable.value}, "
                   f"dim={physics_intent.dimensionality}, "
                   f"requires_figure={physics_intent.requires_figure}, "
                   f"requires_plot={physics_intent.requires_plot}")
        
        if physics_intent.target_parameters:
            params_str = ", ".join([
                f"{p.param_type.value}={p.value}{p.unit or ''}" 
                for p in physics_intent.target_parameters
            ])
            logger.info(f"Extracted parameters: {params_str}")
        
        # Convert PhysicsIntent to PhysicsIntentData (TypedDict for state)
        physics_intent_data: PhysicsIntentData = physics_intent.to_dict()
        
        # ─────────────────────────────────────────────────────────────────
        # 2. LLM-based natural language intent classification
        # ─────────────────────────────────────────────────────────────────
        prompt = f"""You are Mission Control for HEP-CoPilot, a particle physics research assistant.

**USER QUERY:**
{query}

**CONTEXT:**
{context or "None"}

**PHYSICS ANALYSIS (already parsed):**
- Observable type: {physics_intent.observable.value}
- Dimensionality: {physics_intent.dimensionality}D
- Physics process: {physics_intent.physics_process or "unknown"}
- Requires figure: {physics_intent.requires_figure}
- Requires plot generation: {physics_intent.requires_plot}

**YOUR TASK:**
Classify the user's intent and suggest which specialized agents should handle this query.

**AVAILABLE AGENTS:**
1. **text_agent**: Understands sections, paragraphs, methodology, conclusions
2. **table_agent**: Analyzes data tables, extracts measurements, compares values
3. **figure_agent**: Interprets plots, graphs, limit curves, exclusion regions
4. **equation_agent**: Explains equations, mathematical derivations
5. **terminologist_agent**: Defines HEP terms, explains physics concepts

**INTENT CATEGORIES:**
- text_understanding: Methodology, conclusions, analysis description
- table_query: Specific measurements, yields, efficiencies from tables
- figure_interpretation: Limits, exclusions, trends from plots ← REQUIRES figure_agent
- equation_analysis: Formula explanation
- terminology_explanation: Term definitions
- comparison: Compare results across conditions
- general_qa: General questions

**CRITICAL RULES:**
1. If the query asks about LIMITS, EXCLUSIONS, or TRENDS → intent = figure_interpretation
2. If the query asks about a specific FIGURE → intent = figure_interpretation
3. Questions about "95% CL", "upper limit", "observed vs expected" → figure_interpretation
4. For figure_interpretation, figure_agent MUST be first in suggested_agents

**OUTPUT FORMAT (JSON):**
{{
    "intent": "figure_interpretation",
    "confidence": 0.95,
    "reasoning": "User asks for limit at specific mass, requires graph interpretation.",
    "suggested_agents": ["figure_agent", "text_agent"]
}}

Return ONLY the JSON object."""

        try:
            result = ollama_generate_json(prompt, temperature=0.0, max_tokens=512)
            
            llm_intent = result.get('intent', 'general_qa')
            llm_confidence = float(result.get('confidence', 0.5))
            llm_reasoning = result.get('reasoning', '')
            llm_agents = result.get('suggested_agents', ['text_agent'])
            
        except Exception as e:
            logger.warning(f"LLM intent classification failed: {e}, using physics-based fallback")
            llm_intent = 'general_qa'
            llm_confidence = 0.3
            llm_reasoning = f'LLM error: {str(e)}'
            llm_agents = ['text_agent']
        
        # ─────────────────────────────────────────────────────────────────
        # 3. Merge physics intent + LLM intent with evidence enforcement
        # ─────────────────────────────────────────────────────────────────
        final_agents = self._enforce_evidence_routing(
            physics_intent=physics_intent,
            llm_agents=llm_agents,
            llm_intent=llm_intent,
        )
        
        # Override intent if physics analysis strongly indicates figure question
        final_intent = llm_intent
        if physics_intent.is_graph_question and llm_intent not in ('figure_interpretation',):
            logger.warning(f"Overriding LLM intent '{llm_intent}' → 'figure_interpretation' "
                          f"(physics analysis detected graph question)")
            final_intent = 'figure_interpretation'
        
        # Combine confidence
        final_confidence = max(llm_confidence, physics_intent.confidence)
        
        # Build final reasoning
        final_reasoning = llm_reasoning
        if physics_intent.reasoning:
            final_reasoning = f"{llm_reasoning} | Physics: {physics_intent.reasoning}"
        
        # ─────────────────────────────────────────────────────────────────
        # 4. Build IntentClassification with physics_intent embedded
        # ─────────────────────────────────────────────────────────────────
        intent: IntentClassification = {
            'intent': final_intent,
            'confidence': final_confidence,
            'reasoning': final_reasoning,
            'suggested_agents': final_agents,
            'physics_intent': physics_intent_data,
        }
        
        logger.info(f"Final intent: {intent['intent']} (confidence: {intent['confidence']:.2f})")
        logger.info(f"Final agents: {', '.join(intent['suggested_agents'])}")
        
        # Update state
        state['intent'] = intent
        state['physics_intent'] = physics_intent_data
        
        return state
    
    def _enforce_evidence_routing(
        self,
        physics_intent: PhysicsIntent,
        llm_agents: List[str],
        llm_intent: str,
    ) -> List[str]:
        """
        Enforce evidence requirements in agent selection.
        
        CRITICAL: If physics_intent requires figure, figure_agent MUST be included.
        """
        agents = list(llm_agents)
        
        # ─────────────────────────────────────────────────────────────────
        # RULE 1: Graph questions MUST include figure_agent (first position)
        # ─────────────────────────────────────────────────────────────────
        if physics_intent.requires_figure or physics_intent.is_graph_question:
            if 'figure_agent' not in agents:
                agents.insert(0, 'figure_agent')
                logger.info("ENFORCED: Added figure_agent (graph question detected)")
            elif agents[0] != 'figure_agent':
                agents.remove('figure_agent')
                agents.insert(0, 'figure_agent')
                logger.info("ENFORCED: Moved figure_agent to first position")
        
        # ─────────────────────────────────────────────────────────────────
        # RULE 2: Explicit table reference requires table_agent
        # ─────────────────────────────────────────────────────────────────
        if physics_intent.explicit_table_ref is not None:
            if 'table_agent' not in agents:
                agents.append('table_agent')
                logger.info("ENFORCED: Added table_agent (explicit table reference)")
        
        # ─────────────────────────────────────────────────────────────────
        # RULE 3: Text is often helpful for context
        # ─────────────────────────────────────────────────────────────────
        if physics_intent.evidence.text and 'text_agent' not in agents:
            agents.append('text_agent')
        
        # Limit to 3 agents max
        return agents[:3]


# Singleton instance
mission_control = MissionControlAgent()


def mission_control_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """LangGraph node function for Mission Control"""
    return mission_control.classify_intent(state)
