"""
State definitions for HEP-CoPilot LangGraph
TypedDict schemas for agent communication
"""

from typing import TypedDict, List, Dict, Any, Optional, Literal


class UserQuery(TypedDict):
    """User's input query"""
    question: str
    paper_id: Optional[int]
    context: Optional[str]
    timestamp: str


class EvidenceRequirements(TypedDict):
    """What evidence types are required for this question."""
    figure: bool
    table: bool
    text: bool
    figure_type: Optional[str]  # Expected figure type (e.g., "limit_1d_band")
    requires_plot_generation: bool  # Must produce a plot
    requires_numeric_extraction: bool  # Must extract numbers from figure
    requires_band_interpretation: bool  # Must interpret ±1σ/±2σ
    requires_observed_vs_expected: bool  # Must compare obs vs exp


class PhysicsIntentData(TypedDict):
    """Physics-aware intent classification (from utils/physics_intent.py)."""
    observable: str  # limit_1d, limit_2d, efficiency, etc.
    dimensionality: int  # 1 or 2
    confidence: float
    target_parameters: List[Dict[str, Any]]  # Extracted mass, lifetime, etc.
    evidence: EvidenceRequirements
    physics_process: Optional[str]  # stop, hscp, llp, etc.
    model: Optional[str]  # RPV SUSY, etc.
    explicit_figure_ref: Optional[int]
    explicit_table_ref: Optional[int]
    legacy_intent: str  # Backwards compatible string
    reasoning: str


class IntentClassification(TypedDict):
    """Mission Control output: query intent (legacy + physics-aware)."""
    intent: Literal[
        'text_understanding',      # Section/paragraph comprehension
        'table_query',              # Data table questions
        'figure_interpretation',    # Plot/graph analysis
        'equation_analysis',        # Math/formula questions
        'terminology_explanation',  # HEP term definitions
        'cross_reference',          # Paper citations/references
        'comparison',               # Compare multiple sources
        'general_qa'                # General questions
    ]
    confidence: float
    reasoning: str
    suggested_agents: List[str]
    # NEW: Physics-aware intent (optional for backwards compatibility)
    physics_intent: Optional[PhysicsIntentData]


class Evidence(TypedDict):
    """Structured evidence for a claim."""
    source_type: Literal['figure', 'table', 'text', 'equation']
    source_id: Optional[int]
    content: str
    confidence: float
    metadata: Dict[str, Any]


class Claim(TypedDict):
    """A specific scientific claim made by an agent."""
    statement: str
    evidence: List[Evidence]
    is_numeric: bool
    is_limit: bool
    cited_paper_ids: List[int]
    verification_status: Literal['verified', 'unverified', 'contradicted']  # For control agent


class AgentResponse(TypedDict):
    """Individual agent response"""
    agent_name: str
    answer: str
    sources: List[Dict[str, Any]]
    claims: List[Claim]  # NEW: Structured claims
    confidence: float
    metadata: Dict[str, Any]


class SynthesizedResponse(TypedDict):
    """Final synthesized response"""
    answer: str
    sources: List[Dict[str, Any]]
    claims: List[Claim]  # NEW: Verified claims used in final answer
    confidence: float
    agent_contributions: List[str]
    reasoning_steps: List[str]


class ControlDecision(TypedDict):
    """Control agent decision"""
    is_satisfactory: bool
    quality_score: float
    issues: List[str]
    suggestions: List[str]
    should_retry: bool
    retry_strategy: Optional[str]


class SearchScope(TypedDict):
    """Scope for evidence gating."""
    mode: Literal["paper_fixed", "cross_paper"]
    allowed_paper_ids: List[int]


class HEPCoPilotState(TypedDict):
    """Main state for LangGraph orchestration"""
    
    # Input
    user_query: UserQuery
    trace_id: str   # Unique ID for this reasoning chain
    session_id: str # Streamlit session ID
    
    # Scope
    scope: Optional[SearchScope]  # NEW
    
    # Mission Control
    intent: Optional[IntentClassification]
    
    # NEW: Physics-aware intent (parallel to intent for richer routing)
    physics_intent: Optional[PhysicsIntentData]
    
    # NEW: Evidence tracking - what has been produced
    evidence_produced: Optional[Dict[str, Any]]  # {"figure": {...}, "table": {...}, "text": {...}}
    
    # Router
    selected_agents: List[str]
    
    # Agent Responses
    text_agent_response: Optional[AgentResponse]
    table_agent_response: Optional[AgentResponse]
    figure_agent_response: Optional[AgentResponse]
    equation_agent_response: Optional[AgentResponse]
    terminology_agent_response: Optional[AgentResponse]
    reasoning_agent_response: Optional[AgentResponse]  # NEW: BSM reasoning agent
    
    # NEW: Figure agent specific outputs
    generated_plot_path: Optional[str]  # Path to generated HTML plot
    extracted_values: Optional[Dict[str, Any]]  # Numeric values extracted from figure
    
    # Synthesis
    synthesized_response: Optional[SynthesizedResponse]
    
    # Control
    control_decision: Optional[ControlDecision]
    
    # Metadata
    iteration_count: int
    max_iterations: int
    error_messages: List[str]
    execution_time: float


class DatabaseQuery(TypedDict):
    """SQL query for retrieval"""
    sql: str
    parameters: Dict[str, Any]
    description: str


class RetrievalResult(TypedDict):
    """Database retrieval result"""
    query_type: Literal['vector', 'sql', 'hybrid', 'fulltext']
    results: List[Dict[str, Any]]
    total_count: int
    relevance_scores: List[float]


class PaperMetadata(TypedDict):
    """Paper metadata from database"""
    paper_id: int
    title: str
    abstract: str
    authors: List[str]
    arxiv_id: Optional[str]
    publication_date: Optional[str]


class SectionData(TypedDict):
    """Section data from database"""
    section_id: int
    paper_id: int
    title: str
    content: str
    level: int
    position: int
    embedding: Optional[List[float]]


class TableData(TypedDict):
    """Table data from database"""
    table_id: int
    paper_id: int
    caption: str
    row_data: List[Dict[str, Any]]
    parsed_structure: Dict[str, Any]


class EquationData(TypedDict):
    """Equation data from database"""
    equation_id: int
    paper_id: int
    latex: str
    label: Optional[str]
    context: str
    embedding: Optional[List[float]]


class FigureData(TypedDict):
    """Figure data from database"""
    figure_id: int
    paper_id: int
    caption: str
    figure_type: str
    data_points: List[Dict[str, Any]]


# Helper type aliases
AgentName = Literal[
    'mission_control',
    'router',
    'text_agent',
    'table_agent',
    'figure_agent',
    'equation_agent',
    'terminologist_agent',
    'synthesis_agent',
    'control_agent'
]

QueryIntent = Literal[
    'text_understanding',
    'table_query',
    'figure_interpretation',
    'equation_analysis',
    'terminology_explanation',
    'cross_reference',
    'comparison',
    'general_qa'
]
