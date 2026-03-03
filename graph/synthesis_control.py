"""
Synthesis and Control Agents
Final stages of LangGraph: combine responses, validate quality,
and ENFORCE figure evidence for graph-based questions.
"""

from typing import List, Dict, Any, Optional

from graph.state import HEPCoPilotState, SynthesizedResponse, ControlDecision, AgentResponse
from utils.llm_json import ollama_generate_json
from utils.logger import logger


class SynthesisAgent:
    """
    Synthesis Agent: Combine multiple agent responses with evidence enforcement.
    
    Responsibilities:
    - Merge responses from different agents
    - Resolve conflicts
    - Create coherent final answer
    - Attribute sources properly
    - ENFORCE: Graph questions must include figure evidence
    """
    
    def __init__(self):
        logger.info("SynthesisAgent initialized (evidence enforcement enabled)")
    
    def synthesize(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        Synthesize responses from all invoked agents with evidence enforcement.
        
        CRITICAL: For graph-based questions, if figure_agent did not produce
        a valid response with plot, the synthesis MUST flag this deficiency.
        
        HARD STOP HANDLING: If any agent returned hard_stop=True, that response
        becomes the final answer directly (no merge with other agents).
        
        Args:
            state: Current graph state with agent responses
        
        Returns:
            Updated state with synthesized_response
        """
        query = state['user_query']['question']
        physics_intent = state.get('physics_intent')
        
        # ─────────────────────────────────────────────────────────────────
        # HARD STOP CHECK: If any agent hard-stopped, use that directly
        # ─────────────────────────────────────────────────────────────────
        hard_stop_response = self._check_hard_stop(state)
        if hard_stop_response:
            logger.warning(f"🛑 Hard stop detected from {hard_stop_response['agent_name']}")
            synthesized: SynthesizedResponse = {
                'answer': hard_stop_response['answer'],
                'sources': hard_stop_response.get('sources', []),
                'confidence': 0.0,  # Hard stop = zero confidence
                'agent_contributions': [hard_stop_response['agent_name']],
                'reasoning_steps': [
                    f"Hard stop from {hard_stop_response['agent_name']}",
                    f"Reason: {hard_stop_response.get('metadata', {}).get('hard_stop_reason', 'unknown')}"
                ],
                'hard_stop': True,
            }
            state['synthesized_response'] = synthesized
            return state
        
        # Collect all agent responses
        responses = self._collect_responses(state)
        
        if not responses:
            logger.warning("No agent responses to synthesize")
            state['synthesized_response'] = self._create_fallback_response()
            return state
        
        logger.info(f"Synthesizing {len(responses)} agent responses")
        
        # ─────────────────────────────────────────────────────────────────
        # EVIDENCE ENFORCEMENT CHECK
        # ─────────────────────────────────────────────────────────────────
        evidence_issue = self._check_evidence_requirements(state, responses)
        
        if evidence_issue:
            logger.warning(f"Evidence requirement not met: {evidence_issue}")
        
        # Single agent: just use its response
        if len(responses) == 1:
            response = responses[0]
            
            answer = response['answer']
            if evidence_issue:
                answer = f"⚠️ **Note:** {evidence_issue}\n\n{answer}"
            
            synthesized: SynthesizedResponse = {
                'answer': answer,
                'sources': response['sources'],
                'confidence': response['confidence'] * (0.7 if evidence_issue else 1.0),
                'agent_contributions': [response['agent_name']],
                'reasoning_steps': [f"Single agent response from {response['agent_name']}"]
            }
            state['synthesized_response'] = synthesized
            return state
        
        # Multiple agents: use LLM to synthesize
        synthesized = self._synthesize_multi_agent(query, responses, physics_intent, state.get('scope'))
        
        # Add evidence warning if needed
        if evidence_issue:
            synthesized['answer'] = f"⚠️ **Note:** {evidence_issue}\n\n{synthesized['answer']}"
            synthesized['confidence'] *= 0.7
            synthesized['reasoning_steps'].append(f"Evidence issue: {evidence_issue}")
        
        # Add plot path if generated
        plot_path = state.get('generated_plot_path')
        if plot_path:
            synthesized['answer'] += f"\n\n📊 **Generated plot:** `{plot_path}`"
            synthesized['sources'].append({'type': 'generated_plot', 'path': plot_path})
        
        state['synthesized_response'] = synthesized
        
        logger.info(f"Synthesis complete (confidence: {synthesized['confidence']:.2f})")
        
        return state
    
    def _check_hard_stop(self, state: HEPCoPilotState) -> Optional[AgentResponse]:
        """
        Check if any agent returned a hard_stop response.
        
        NOTE: reasoning_agent hard_stop is informational only and does NOT
        trigger retry. Only figure_agent and table_agent hard_stops are critical.
        
        Returns the hard_stop response if found, None otherwise.
        """
        # Only these agents can trigger hard stop (not reasoning_agent)
        critical_agent_keys = [
            'figure_agent_response',
            'table_agent_response',
        ]
        
        for key in critical_agent_keys:
            response = state.get(key)
            if response and response.get('metadata', {}).get('hard_stop'):
                return response
        
        return None
    
    def _check_evidence_requirements(
        self,
        state: HEPCoPilotState,
        responses: List[AgentResponse]
    ) -> Optional[str]:
        """
        Check if evidence requirements from physics_intent are satisfied.
        
        Returns:
            Error message if requirements not met, None otherwise.
        """
        physics_intent = state.get('physics_intent')
        if not physics_intent:
            return None
        
        evidence = physics_intent.get('evidence', {})
        
        # Check figure requirement
        if evidence.get('figure') or evidence.get('requires_plot_generation'):
            # Look for figure_agent response
            figure_response = state.get('figure_agent_response')
            
            if not figure_response:
                return ("This question requires figure-based evidence, but no figure was retrieved. "
                       "Please rephrase or specify a figure number.")
            
            if figure_response.get('confidence', 0) < 0.3:
                return ("This question requires figure-based evidence, but figure retrieval "
                       "had low confidence. The answer may be incomplete.")
            
            # Check if plot was generated when required
            if evidence.get('requires_plot_generation'):
                plot_path = state.get('generated_plot_path')
                if not plot_path:
                    return ("This question requires plot generation for proper interpretation, "
                           "but no plot could be generated. The answer may lack visual evidence.")
        
        # Check table requirement
        if evidence.get('table'):
            table_response = state.get('table_agent_response')
            if not table_response or table_response.get('confidence', 0) < 0.3:
                return ("This question may require table data, but no relevant tables were found.")
        
        return None
    
    def _collect_responses(self, state: HEPCoPilotState) -> List[AgentResponse]:
        """Collect all agent responses from state"""
        responses = []
        
        response_keys = [
            'text_agent_response',
            'table_agent_response',
            'figure_agent_response',
            'equation_agent_response',
            'terminology_agent_response',
            'reasoning_agent_response',  # NEW: Include BSM reasoning agent
        ]
        
        for key in response_keys:
            response = state.get(key)
            if response:
                responses.append(response)
        
        return responses
    
    def _synthesize_multi_agent(
        self,
        query: str,
        responses: List[AgentResponse],
        physics_intent: Optional[Dict] = None,
        scope_config: Optional[Dict[str, Any]] = None
    ) -> SynthesizedResponse:
        """Synthesize multiple agent responses using LLM"""
        
        # Format responses for prompt
        responses_text = "\n\n".join([
            f"**{r['agent_name'].upper()}** (confidence: {r['confidence']:.2f})\n{r['answer']}"
            for r in responses
        ])
        
        # Add physics context if available
        physics_context = ""
        if physics_intent:
            physics_context = f"""
**PHYSICS CONTEXT:**
- Observable: {physics_intent.get('observable', 'unknown')}
- Requires figure: {physics_intent.get('evidence', {}).get('figure', False)}
- Target parameters: {physics_intent.get('target_parameters', [])}
"""
        
        # Strict Mode Instruction
        strict_instruction = ""
        if scope_config and scope_config.get('strict_mode'):
            strict_instruction = """
**STRICT EVIDENCE MODE ACTIVE:**
- You are FORBIDDEN from making any numeric claim or stating any model limit unless you can cite a specific Figure or Table from the retrieved sources.
- If you cannot find a specific source for a claim, DO NOT MAKE THE CLAIM.
- If sources are missing/insufficient, explicitly state 'Insufficient evidence to answer'.
- Do not make general statements about "typical limits". Only quote the retrieved data.
"""

        prompt = f"""You are synthesizing responses from multiple expert agents for a particle physics question.

**USER QUESTION:**
{query}
{physics_context}
**AGENT RESPONSES:**
{responses_text}

{strict_instruction}

**YOUR TASK:**
Create a unified, coherent answer that:
1. Combines insights from all agents
2. Resolves any conflicts
3. Attributes information to sources
4. Provides overall confidence

**REQUIREMENTS:**
- Prioritize higher-confidence responses
- For limit/exclusion questions, cite specific numeric values
- If a figure was used, reference it in the answer
- Be concise but complete

**OUTPUT FORMAT (JSON):**
{{
    "answer": "Synthesized final answer",
    "sources": [{{"agent": "text_agent", "info": "..."}}],
    "confidence": 0.85,
    "agent_contributions": ["text_agent", "table_agent"],
    "reasoning_steps": ["Step 1: ...", "Step 2: ..."]
}}

Return ONLY the JSON object."""

        try:
            result = ollama_generate_json(prompt, temperature=0.2, max_tokens=2048)
            
            # Combine all sources
            all_sources = []
            for r in responses:
                all_sources.extend(r.get('sources', []))
            
            synthesized: SynthesizedResponse = {
                'answer': result.get('answer', 'No synthesis generated'),
                'sources': result.get('sources', all_sources),
                'claims': [], # Populated below from agent responses
                'confidence': float(result.get('confidence', 0.5)),
                'agent_contributions': result.get('agent_contributions', [r['agent_name'] for r in responses]),
                'reasoning_steps': result.get('reasoning_steps', [])
            }
            
            # Aggregate claims from all agents
            all_claims = []
            for r in responses:
                claims = r.get('claims', [])
                if claims:
                    all_claims.extend(claims)
            
            # Filter claims that are mentioned in the final answer (simple heuristic)
            final_claims = []
            for c in all_claims:
                 # If claim statement is significantly present in answer (naive check)
                 # Or if it's a numeric claim which is likely important
                 final_claims.append(c) # For now include all claims from selected agents
            
            synthesized['claims'] = final_claims
            
            return synthesized
        
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            
            # Fallback: use highest-confidence response
            best_response = max(responses, key=lambda r: r['confidence'])
            
            return {
                'answer': best_response['answer'],
                'sources': best_response['sources'],
                'confidence': best_response['confidence'] * 0.8,
                'agent_contributions': [best_response['agent_name']],
                'reasoning_steps': [f"Fallback: using {best_response['agent_name']} response"]
            }
    
    def _create_fallback_response(self) -> SynthesizedResponse:
        """Create fallback response when no agents responded"""
        return {
            'answer': 'No agents were able to process this query.',
            'sources': [],
            'confidence': 0.0,
            'agent_contributions': [],
            'reasoning_steps': ['No agent responses available']
        }


class ControlAgent:
    """
    Control Agent: Quality validation and retry logic
    
    Responsibilities:
    - Validate response quality
    - Check for hallucinations
    - Decide if retry is needed
    - Suggest improvements
    """
    
    def __init__(self):
        logger.info("ControlAgent initialized")
    
    def validate(self, state: HEPCoPilotState) -> HEPCoPilotState:
        """
        Validate synthesized response quality
        
        Args:
            state: Current graph state with synthesized response
        
        Returns:
            Updated state with control_decision
        """
        query = state['user_query']['question']
        synthesized = state.get('synthesized_response')
        
        if not synthesized:
            logger.warning("No synthesized response to validate")
            state['control_decision'] = self._create_reject_decision(
                "No response generated"
            )
            return state
        
        logger.info("Control Agent validating response quality")
        
        # Validate response
        decision = self._validate_response(query, synthesized, state)
        state['control_decision'] = decision
        
        logger.info(f"Control decision: {'ACCEPT' if decision['is_satisfactory'] else 'REJECT'} "
                   f"(quality: {decision['quality_score']:.2f})")
        
        return state
    
    def _validate_response(
        self,
        query: str,
        synthesized: SynthesizedResponse,
        state: HEPCoPilotState
    ) -> ControlDecision:
        """Validate response using Ollama (graceful degradation if unavailable)."""
        
        # ─────────────────────────────────────────────────────────────────
        # HARD STOP CHECK: If any agent returned hard_stop, immediately reject
        # ─────────────────────────────────────────────────────────────────
        for agent_key in ['figure_agent_response', 'table_agent_response', 'text_agent_response']:
            agent_response = state.get(agent_key)
            if agent_response and agent_response.get('metadata', {}).get('hard_stop'):
                hard_stop_reason = agent_response.get('metadata', {}).get('hard_stop_reason', 'unknown')
                logger.error(f"🛑 HARD STOP detected from {agent_key}: {hard_stop_reason}")
                return {
                    'is_satisfactory': False,
                    'quality_score': 0.0,
                    'issues': [
                        f"Hard stop: {hard_stop_reason}",
                        agent_response.get('answer', 'No answer generated')
                    ],
                    'suggestions': [
                        "Specify a different figure or table",
                        "Check if the required data is properly ingested",
                        "Rephrase the question with explicit references"
                    ],
                    'should_retry': False,  # Don't auto-retry hard stops
                    'retry_strategy': None,
                    'hard_stop': True,
                }
        
        # ─────────────────────────────────────────────────────────────────
        # OBSERVABLE CONSISTENCY CHECK: Reject if figure doesn't match question
        # ─────────────────────────────────────────────────────────────────
        observable_rejection = self._check_observable_consistency(state)
        if observable_rejection:
            logger.error(f"🛑 Observable consistency REJECT: {observable_rejection}")
            return {
                'is_satisfactory': False,
                'quality_score': 0.0,
                'issues': [observable_rejection],
                'suggestions': [
                    "The retrieved figure is about a different particle/process than asked",
                    "Please verify the paper contains data about the requested observable",
                    "Try rephrasing with explicit figure/table references"
                ],
                'should_retry': False,
                'retry_strategy': None,
                'observable_mismatch': True,
            }
        
        # ─────────────────────────────────────────────────────────────────
        # PHYSICS HALLUCINATION CHECK: Quick heuristic before LLM validation
        # ─────────────────────────────────────────────────────────────────
        hallucination_issue = self._check_physics_hallucination(query, synthesized, state)
        if hallucination_issue:
            logger.warning(f"⚠️ Potential physics hallucination detected: {hallucination_issue}")
        
        prompt = f"""You are a quality control agent for a particle physics assistant.

**USER QUESTION:**
{query}

**GENERATED ANSWER:**
{synthesized['answer']}

**CONFIDENCE:**
{synthesized['confidence']}

**SOURCES:**
{len(synthesized['sources'])} sources cited

**YOUR TASK:**
Evaluate if this answer is satisfactory.

**CHECK FOR:**
1. Relevance: Does it answer the question?
2. Accuracy: Is the physics correct?
3. Completeness: Is anything missing?
4. Clarity: Is it understandable?
5. Sources: Are claims properly cited?

**OUTPUT FORMAT (JSON):**
{{
    "is_satisfactory": true/false,
    "quality_score": 0.85,
    "issues": ["Issue 1", "Issue 2"],
    "suggestions": ["Suggestion 1"],
    "should_retry": false,
    "retry_strategy": "query_reformulation" or null
}}

Return ONLY the JSON object."""

        try:
            # Use Ollama instead of Gemini for validation
            result = ollama_generate_json(
                prompt=prompt,
                temperature=0.0,
                max_tokens=1024
            )
            
            decision: ControlDecision = {
                'is_satisfactory': bool(result.get('is_satisfactory', True)),
                'quality_score': float(result.get('quality_score', synthesized['confidence'])),
                'issues': result.get('issues', []),
                'suggestions': result.get('suggestions', []),
                'should_retry': bool(result.get('should_retry', False)),
                'retry_strategy': result.get('retry_strategy')
            }
            
            # ─────────────────────────────────────────────────────────────────
            # CLAIM EVIDENCE CHECK (Strict Mode Enforcement)
            # ─────────────────────────────────────────────────────────────────
            # If any limit/numeric claim lacks evidence, HARD REJECT
            claims = synthesized.get('claims', [])
            for claim in claims:
                if claim.get('is_numeric') or claim.get('is_limit'):
                    evidence = claim.get('evidence', [])
                    if not evidence:
                         logger.warning(f"Rejecting response: Claim lacks evidence: {claim.get('statement')}")
                         decision['is_satisfactory'] = False
                         decision['issues'].append(f"Claim lacks evidence: {claim.get('statement')}")
                         decision['quality_score'] = 0.2
            
            # Don't retry if max iterations reached
            if state.get('iteration_count', 0) >= state.get('max_iterations', 3):
                decision['should_retry'] = False
            
            return decision
        
        except Exception as e:
            logger.error(f"Control validation failed: {e}")
            
            # Fallback: accept with low quality score
            return {
                'is_satisfactory': True,
                'quality_score': 0.6,
                'issues': [f"Validation error: {str(e)}"],
                'suggestions': [],
                'should_retry': False,
                'retry_strategy': None
            }
    
    def _check_observable_consistency(self, state: HEPCoPilotState) -> Optional[str]:
        """
        Check if the retrieved figure is physics-consistent with the question.
        
        Returns error message if inconsistent, None if OK.
        """
        try:
            from utils.observable_guard import (
                extract_question_physics,
                extract_figure_physics,
                are_particles_compatible,
                ParticleType,
            )
            
            query = state['user_query']['question']
            figure_response = state.get('figure_agent_response')
            
            if not figure_response:
                return None  # No figure to check
            
            # Check if figure_agent already flagged observable mismatch
            metadata = figure_response.get('metadata', {})
            if metadata.get('observable_guard_rejection'):
                rejection_reasons = metadata.get('rejection_reasons', [])
                if rejection_reasons:
                    return rejection_reasons[0]
            
            # Extract physics from question
            q_physics = extract_question_physics(query)
            if q_physics.primary_particle == ParticleType.UNKNOWN:
                return None  # Can't check without knowing what particle is asked
            
            # Get figure caption from sources or metadata
            figure_caption = ""
            sources = figure_response.get('sources', [])
            for src in sources:
                if isinstance(src, dict):
                    if src.get('type') == 'figure':
                        figure_caption = src.get('caption', '')
                        break
            
            # Also check synthesized answer for figure mentions
            answer = figure_response.get('answer', '')
            
            # Extract physics from figure
            f_physics = extract_figure_physics(
                caption=figure_caption,
                observable_field=None,
                metadata=metadata.get('figure_metadata'),
            )
            
            # Check compatibility
            if f_physics.primary_particle != ParticleType.UNKNOWN:
                if not are_particles_compatible(q_physics.primary_particle, f_physics.primary_particle):
                    return (
                        f"PHYSICS MISMATCH: Question asks about {q_physics.primary_particle.value}, "
                        f"but the figure shows data for {f_physics.primary_particle.value}. "
                        f"These are incompatible observables."
                    )
            
            return None
            
        except Exception as e:
            logger.warning(f"Observable consistency check failed: {e}")
            return None  # Don't block on check failure
    
    def _check_physics_hallucination(
        self,
        query: str,
        synthesized: SynthesizedResponse,
        state: HEPCoPilotState
    ) -> Optional[str]:
        """
        Quick heuristic check for physics hallucinations.
        
        Common patterns:
        1. Answer mentions particle X when question asks about particle Y
        2. Answer claims specific mass limits without corresponding figure data
        3. Answer mixes results from different experiments incorrectly
        """
        try:
            from utils.observable_guard import extract_question_physics, ParticleType
            
            q_physics = extract_question_physics(query)
            answer = synthesized.get('answer', '').lower()
            
            # If question is about gluino, answer shouldn't be primarily about stop
            particle_mentions = {
                'gluino': answer.count('gluino'),
                'stop': answer.count('stop') + answer.count('top squark'),
                'sbottom': answer.count('sbottom') + answer.count('bottom squark'),
                'chargino': answer.count('chargino'),
                'neutralino': answer.count('neutralino'),
            }
            
            if q_physics.primary_particle == ParticleType.GLUINO:
                # Answer should mention gluino more than stop
                if particle_mentions['stop'] > particle_mentions['gluino'] + 2:
                    return (
                        f"Answer mentions 'stop/top squark' ({particle_mentions['stop']} times) "
                        f"more than 'gluino' ({particle_mentions['gluino']} times), "
                        f"but question is about gluino."
                    )
            
            elif q_physics.primary_particle == ParticleType.STOP:
                # Answer should mention stop more than gluino
                if particle_mentions['gluino'] > particle_mentions['stop'] + 2:
                    return (
                        f"Answer mentions 'gluino' ({particle_mentions['gluino']} times) "
                        f"more than 'stop' ({particle_mentions['stop']} times), "
                        f"but question is about stop/top squark."
                    )
            
            return None
            
        except Exception as e:
            logger.warning(f"Hallucination check failed: {e}")
            return None
    
    def _create_reject_decision(self, reason: str) -> ControlDecision:
        """Create a rejection decision"""
        return {
            'is_satisfactory': False,
            'quality_score': 0.0,
            'issues': [reason],
            'suggestions': ['Retry with different agents'],
            'should_retry': True,
            'retry_strategy': 'agent_reselection'
        }


# Singleton instances
synthesis_agent = SynthesisAgent()
control_agent = ControlAgent()


# LangGraph node functions
def synthesis_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """LangGraph node for Synthesis"""
    return synthesis_agent.synthesize(state)


def control_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """LangGraph node for Control"""
    return control_agent.validate(state)


# Conditional edge function
def should_retry(state: HEPCoPilotState) -> bool:
    """Check if response should be retried"""
    decision = state.get('control_decision')
    if not decision:
        return False
    return decision.get('should_retry', False)
