"""
Observable Consistency Guard

CRITICAL: Prevents physics hallucinations by ensuring retrieved figures
match the physics process/particle asked about in the question.

Problem this solves:
- User asks: "gluino mass limit"
- System retrieves: top squark cross-section plot  
- Without guard: ReasoningAgent hallucinates using wrong figure
- With guard: Mismatch detected → REJECT before hallucination

This is a HARD check, not a soft LLM prompt suggestion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from enum import Enum

from utils.logger import logger


class ParticleType(str, Enum):
    """SUSY and BSM particles we need to distinguish."""
    GLUINO = "gluino"
    STOP = "stop"           # Top squark
    SBOTTOM = "sbottom"     # Bottom squark
    SQUARK = "squark"       # Light squarks
    SLEPTON = "slepton"
    CHARGINO = "chargino"
    NEUTRALINO = "neutralino"
    WINO = "wino"
    BINO = "bino"
    HIGGSINO = "higgsino"
    STAU = "stau"
    SMUON = "smuon"
    SELECTRON = "selectron"
    SNEUTRINO = "sneutrino"
    GRAVITINO = "gravitino"
    HSCP = "hscp"           # Heavy stable charged particle
    LLP = "llp"             # Long-lived particle (generic)
    HIGGS = "higgs"
    Z_PRIME = "zprime"
    W_PRIME = "wprime"
    DARK_PHOTON = "dark_photon"
    ALP = "alp"             # Axion-like particle
    UNKNOWN = "unknown"


class ObservableType(str, Enum):
    """What's being measured/plotted."""
    MASS_LIMIT = "mass_limit"
    CROSS_SECTION_LIMIT = "cross_section_limit"
    CROSS_SECTION_MEASUREMENT = "cross_section_measurement"
    EXCLUSION_2D = "exclusion_2d"
    EFFICIENCY = "efficiency"
    ACCEPTANCE = "acceptance"
    LIFETIME_LIMIT = "lifetime_limit"
    BRANCHING_RATIO = "branching_ratio"
    COUPLING_LIMIT = "coupling_limit"
    EVENT_YIELD = "event_yield"
    KINEMATIC_DISTRIBUTION = "kinematic_distribution"
    OTHER = "other"


# ═══════════════════════════════════════════════════════════════════════════
# PARTICLE EXTRACTION PATTERNS
# ═══════════════════════════════════════════════════════════════════════════

PARTICLE_PATTERNS: Dict[ParticleType, List[re.Pattern]] = {
    ParticleType.GLUINO: [
        re.compile(r'\bgluino\b', re.I),
        re.compile(r'\b~g\b'),
        re.compile(r'\\tilde\{?g\}?', re.I),
        re.compile(r'm_{\s*\\tilde\{?g\}?\s*}'),
        re.compile(r'm_gluino', re.I),
        re.compile(r'gluino.*mass', re.I),
        re.compile(r'mass.*gluino', re.I),
    ],
    ParticleType.STOP: [
        re.compile(r'\btop\s*squark\b', re.I),
        re.compile(r'\bstop\b(?!\s*point|\s*sign|\s*here)', re.I),  # Avoid "stop" as verb
        re.compile(r'\b~t\b'),
        re.compile(r'\\tilde\{?t\}?', re.I),
        re.compile(r'\bt_?1\b', re.I),  # t1 (lighter stop)
        re.compile(r'm_{\s*\\tilde\{?t\}?\s*}'),
        re.compile(r'm_stop', re.I),
        re.compile(r'stop.*mass', re.I),
        re.compile(r'mass.*stop', re.I),
        re.compile(r'\bstop\s*pair\b', re.I),
    ],
    ParticleType.SBOTTOM: [
        re.compile(r'\bbottom\s*squark\b', re.I),
        re.compile(r'\bsbottom\b', re.I),
        re.compile(r'\b~b\b'),
        re.compile(r'\\tilde\{?b\}?', re.I),
        re.compile(r'm_sbottom', re.I),
    ],
    ParticleType.SQUARK: [
        re.compile(r'\bsquark\b(?!.*top)(?!.*bottom)', re.I),  # Generic squark
        re.compile(r'\blight\s*squark\b', re.I),
        re.compile(r'\b~q\b'),
    ],
    ParticleType.CHARGINO: [
        re.compile(r'\bchargino\b', re.I),
        re.compile(r'\\tilde\{?\\chi\}?\^?\{?\+?\-?\}?_?\{?1?\}?', re.I),
        re.compile(r'\bC1\b'),
    ],
    ParticleType.NEUTRALINO: [
        re.compile(r'\bneutralino\b', re.I),
        re.compile(r'\\tilde\{?\\chi\}?\^?\{?0\}?_?\{?[1234]?\}?', re.I),
        re.compile(r'\bN1\b|\bN2\b', re.I),
        re.compile(r'\bLSP\b'),  # Lightest SUSY particle
    ],
    ParticleType.SLEPTON: [
        re.compile(r'\bslepton\b', re.I),
        re.compile(r'\b~l\b'),
    ],
    ParticleType.STAU: [
        re.compile(r'\bstau\b', re.I),
        re.compile(r'\\tilde\{?\\tau\}?', re.I),
    ],
    ParticleType.HSCP: [
        re.compile(r'\bHSCP\b'),
        re.compile(r'heavy\s*stable\s*charged', re.I),
        re.compile(r'long.?lived\s*charged', re.I),
        re.compile(r'R-?hadron', re.I),
    ],
    ParticleType.LLP: [
        re.compile(r'\bLLP\b'),
        re.compile(r'long.?lived\s*particle', re.I),
        re.compile(r'displaced\s*vertex', re.I),
        re.compile(r'displaced\s*lepton', re.I),
    ],
    ParticleType.HIGGS: [
        re.compile(r'\bHiggs\b', re.I),
        re.compile(r'\bH\s*->\b', re.I),
        re.compile(r'\bh\s*\\to\b', re.I),
        re.compile(r'm_H\b', re.I),
    ],
}

# ═══════════════════════════════════════════════════════════════════════════
# OBSERVABLE EXTRACTION PATTERNS
# ═══════════════════════════════════════════════════════════════════════════

OBSERVABLE_PATTERNS: Dict[ObservableType, List[re.Pattern]] = {
    ObservableType.MASS_LIMIT: [
        re.compile(r'mass\s*limit', re.I),
        re.compile(r'limit.*mass', re.I),
        re.compile(r'lower\s*limit.*mass', re.I),
        re.compile(r'excluded.*mass', re.I),
        re.compile(r'mass.*excluded', re.I),
        re.compile(r'm_\w+.*>.*GeV', re.I),
    ],
    ObservableType.CROSS_SECTION_LIMIT: [
        re.compile(r'cross.?section\s*limit', re.I),
        re.compile(r'limit.*cross.?section', re.I),
        re.compile(r'upper\s*limit.*sigma', re.I),
        re.compile(r'95%?\s*CL.*cross.?section', re.I),
        re.compile(r'σ\s*limit', re.I),
        re.compile(r'\\sigma.*limit', re.I),
    ],
    ObservableType.EXCLUSION_2D: [
        re.compile(r'exclusion\s*contour', re.I),
        re.compile(r'excluded\s*region', re.I),
        re.compile(r'2D\s*exclusion', re.I),
        re.compile(r'exclusion.*plane', re.I),
        re.compile(r'm_\w+\s*vs\s*m_\w+', re.I),
    ],
    ObservableType.EFFICIENCY: [
        re.compile(r'\befficiency\b', re.I),
        re.compile(r'selection\s*efficiency', re.I),
        re.compile(r'trigger\s*efficiency', re.I),
        re.compile(r'reconstruction\s*efficiency', re.I),
    ],
    ObservableType.LIFETIME_LIMIT: [
        re.compile(r'lifetime\s*limit', re.I),
        re.compile(r'c\\?tau\s*limit', re.I),
        re.compile(r'proper\s*decay\s*length', re.I),
    ],
}


@dataclass
class QuestionPhysics:
    """Physics content extracted from user question."""
    particles: Set[ParticleType] = field(default_factory=set)
    observable: ObservableType = ObservableType.OTHER
    raw_question: str = ""
    confidence: float = 0.5
    reasoning: str = ""
    
    @property
    def primary_particle(self) -> ParticleType:
        """Return the most specific particle, or UNKNOWN."""
        if not self.particles:
            return ParticleType.UNKNOWN
        # Priority: specific > generic
        priority = [
            ParticleType.GLUINO, ParticleType.STOP, ParticleType.SBOTTOM,
            ParticleType.CHARGINO, ParticleType.NEUTRALINO, ParticleType.STAU,
            ParticleType.HSCP, ParticleType.LLP, ParticleType.HIGGS,
            ParticleType.SQUARK, ParticleType.SLEPTON,
        ]
        for p in priority:
            if p in self.particles:
                return p
        return list(self.particles)[0]


@dataclass
class FigurePhysics:
    """Physics content extracted from figure metadata."""
    particles: Set[ParticleType] = field(default_factory=set)
    observable: ObservableType = ObservableType.OTHER
    figure_id: int = 0
    caption: str = ""
    confidence: float = 0.5
    reasoning: str = ""
    
    @property
    def primary_particle(self) -> ParticleType:
        """Return the most specific particle, or UNKNOWN."""
        if not self.particles:
            return ParticleType.UNKNOWN
        priority = [
            ParticleType.GLUINO, ParticleType.STOP, ParticleType.SBOTTOM,
            ParticleType.CHARGINO, ParticleType.NEUTRALINO, ParticleType.STAU,
            ParticleType.HSCP, ParticleType.LLP, ParticleType.HIGGS,
            ParticleType.SQUARK, ParticleType.SLEPTON,
        ]
        for p in priority:
            if p in self.particles:
                return p
        return list(self.particles)[0]


@dataclass
class ConsistencyResult:
    """Result of observable consistency check."""
    is_consistent: bool
    confidence: float
    question_physics: QuestionPhysics
    figure_physics: FigurePhysics
    mismatch_reason: Optional[str] = None
    severity: str = "none"  # "none", "warning", "critical"
    
    def to_dict(self) -> Dict:
        return {
            "is_consistent": self.is_consistent,
            "confidence": self.confidence,
            "question_particle": self.question_physics.primary_particle.value,
            "figure_particle": self.figure_physics.primary_particle.value,
            "question_observable": self.question_physics.observable.value,
            "figure_observable": self.figure_physics.observable.value,
            "mismatch_reason": self.mismatch_reason,
            "severity": self.severity,
        }


# ═══════════════════════════════════════════════════════════════════════════
# EXTRACTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def extract_particles_from_text(text: str) -> Set[ParticleType]:
    """Extract all mentioned particles from text."""
    particles = set()
    
    for particle_type, patterns in PARTICLE_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(text):
                particles.add(particle_type)
                break  # One match per particle type is enough
    
    return particles


def extract_observable_from_text(text: str) -> ObservableType:
    """Extract the observable type from text."""
    for obs_type, patterns in OBSERVABLE_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(text):
                return obs_type
    return ObservableType.OTHER


def extract_question_physics(question: str) -> QuestionPhysics:
    """
    Extract physics content from user question.
    
    Args:
        question: User's question text
    
    Returns:
        QuestionPhysics with extracted particles and observable
    """
    particles = extract_particles_from_text(question)
    observable = extract_observable_from_text(question)
    
    reasoning_parts = []
    if particles:
        reasoning_parts.append(f"Particles: {[p.value for p in particles]}")
    else:
        reasoning_parts.append("No specific particle detected")
    reasoning_parts.append(f"Observable: {observable.value}")
    
    confidence = 0.5
    if particles:
        confidence += 0.25
    if observable != ObservableType.OTHER:
        confidence += 0.25
    
    return QuestionPhysics(
        particles=particles,
        observable=observable,
        raw_question=question,
        confidence=min(confidence, 1.0),
        reasoning="; ".join(reasoning_parts),
    )


def extract_figure_physics(
    caption: str,
    observable_field: Optional[str] = None,
    metadata: Optional[Dict] = None,
    figure_id: int = 0,
) -> FigurePhysics:
    """
    Extract physics content from figure metadata.
    
    Args:
        caption: Figure caption text
        observable_field: Observable field from DB (if available)
        metadata: Additional metadata JSON
        figure_id: Figure ID for reference
    
    Returns:
        FigurePhysics with extracted particles and observable
    """
    # Combine all text sources
    text_sources = [caption or ""]
    if observable_field:
        text_sources.append(observable_field)
    if metadata:
        # Extract text from metadata JSON
        if isinstance(metadata, dict):
            for key in ['title', 'description', 'y_header', 'x_header']:
                if key in metadata and metadata[key]:
                    text_sources.append(str(metadata[key]))
    
    combined_text = " ".join(text_sources)
    
    particles = extract_particles_from_text(combined_text)
    observable = extract_observable_from_text(combined_text)
    
    # If observable_field is explicit, use it
    if observable_field:
        field_lower = observable_field.lower()
        if "cross" in field_lower and "section" in field_lower:
            if "limit" in field_lower or "upper" in field_lower:
                observable = ObservableType.CROSS_SECTION_LIMIT
            else:
                observable = ObservableType.CROSS_SECTION_MEASUREMENT
        elif "efficiency" in field_lower:
            observable = ObservableType.EFFICIENCY
    
    reasoning_parts = []
    if particles:
        reasoning_parts.append(f"Particles: {[p.value for p in particles]}")
    else:
        reasoning_parts.append("No specific particle detected in caption")
    reasoning_parts.append(f"Observable: {observable.value}")
    
    confidence = 0.5
    if particles:
        confidence += 0.25
    if observable != ObservableType.OTHER:
        confidence += 0.25
    
    return FigurePhysics(
        particles=particles,
        observable=observable,
        figure_id=figure_id,
        caption=caption or "",
        confidence=min(confidence, 1.0),
        reasoning="; ".join(reasoning_parts),
    )


# ═══════════════════════════════════════════════════════════════════════════
# CONSISTENCY CHECK
# ═══════════════════════════════════════════════════════════════════════════

# Particles that should NEVER be confused with each other
INCOMPATIBLE_PARTICLES: List[Tuple[ParticleType, ParticleType]] = [
    (ParticleType.GLUINO, ParticleType.STOP),
    (ParticleType.GLUINO, ParticleType.SBOTTOM),
    (ParticleType.GLUINO, ParticleType.SQUARK),
    (ParticleType.GLUINO, ParticleType.SLEPTON),
    (ParticleType.STOP, ParticleType.SBOTTOM),
    (ParticleType.STOP, ParticleType.SLEPTON),
    (ParticleType.STOP, ParticleType.CHARGINO),
    (ParticleType.CHARGINO, ParticleType.NEUTRALINO),
    (ParticleType.HIGGS, ParticleType.GLUINO),
    (ParticleType.HIGGS, ParticleType.STOP),
]


def are_particles_compatible(p1: ParticleType, p2: ParticleType) -> bool:
    """
    Check if two particles are compatible (could be in same analysis).
    
    Some particles are studied together (e.g., gluino decaying to neutralino),
    but others should never be confused (e.g., gluino vs stop).
    """
    if p1 == p2:
        return True
    if p1 == ParticleType.UNKNOWN or p2 == ParticleType.UNKNOWN:
        return True  # Unknown is always compatible
    
    # Check incompatible pairs (both directions)
    for pair in INCOMPATIBLE_PARTICLES:
        if (p1, p2) == pair or (p2, p1) == pair:
            return False
    
    return True


def check_observable_consistency(
    question: str,
    figure_caption: str,
    figure_observable: Optional[str] = None,
    figure_metadata: Optional[Dict] = None,
    figure_id: int = 0,
) -> ConsistencyResult:
    """
    Check if a figure is physics-consistent with the question.
    
    This is the MAIN GUARD function. It performs a HARD check to prevent
    the system from using a figure about particle X to answer a question
    about particle Y.
    
    Args:
        question: User's question
        figure_caption: Figure caption text
        figure_observable: Observable field from DB
        figure_metadata: Additional metadata
        figure_id: Figure ID
    
    Returns:
        ConsistencyResult indicating if the figure matches the question
    """
    q_physics = extract_question_physics(question)
    f_physics = extract_figure_physics(
        caption=figure_caption,
        observable_field=figure_observable,
        metadata=figure_metadata,
        figure_id=figure_id,
    )
    
    # ─────────────────────────────────────────────────────────────────
    # HARD CHECK: Primary particle must match
    # ─────────────────────────────────────────────────────────────────
    q_particle = q_physics.primary_particle
    f_particle = f_physics.primary_particle
    
    # If question has specific particle but figure has different one → CRITICAL
    if q_particle != ParticleType.UNKNOWN and f_particle != ParticleType.UNKNOWN:
        if not are_particles_compatible(q_particle, f_particle):
            reason = (
                f"PARTICLE MISMATCH: Question asks about {q_particle.value}, "
                f"but figure shows {f_particle.value}. "
                f"These are incompatible physics observables."
            )
            logger.warning(f"🛑 Observable guard REJECT: {reason}")
            return ConsistencyResult(
                is_consistent=False,
                confidence=0.95,  # Very confident this is wrong
                question_physics=q_physics,
                figure_physics=f_physics,
                mismatch_reason=reason,
                severity="critical",
            )
    
    # If question has particle but figure has NONE detected → WARNING
    if q_particle != ParticleType.UNKNOWN and f_particle == ParticleType.UNKNOWN:
        reason = (
            f"Question asks about {q_particle.value}, but figure caption "
            f"doesn't clearly mention this particle. May be irrelevant."
        )
        logger.info(f"⚠️ Observable guard WARNING: {reason}")
        return ConsistencyResult(
            is_consistent=True,  # Allow but with warning
            confidence=0.6,
            question_physics=q_physics,
            figure_physics=f_physics,
            mismatch_reason=reason,
            severity="warning",
        )
    
    # ─────────────────────────────────────────────────────────────────
    # SOFT CHECK: Observable type should roughly match
    # ─────────────────────────────────────────────────────────────────
    q_obs = q_physics.observable
    f_obs = f_physics.observable
    
    # If asking for mass limit but figure shows efficiency → WARNING
    if q_obs == ObservableType.MASS_LIMIT and f_obs == ObservableType.EFFICIENCY:
        reason = (
            f"Question asks about mass limit, but figure shows efficiency. "
            f"This figure may not directly answer the question."
        )
        return ConsistencyResult(
            is_consistent=True,  # Allow but with warning
            confidence=0.7,
            question_physics=q_physics,
            figure_physics=f_physics,
            mismatch_reason=reason,
            severity="warning",
        )
    
    # ─────────────────────────────────────────────────────────────────
    # PASSED: Figures appears consistent
    # ─────────────────────────────────────────────────────────────────
    return ConsistencyResult(
        is_consistent=True,
        confidence=min(q_physics.confidence, f_physics.confidence),
        question_physics=q_physics,
        figure_physics=f_physics,
        mismatch_reason=None,
        severity="none",
    )


def check_figures_consistency(
    question: str,
    figures: List[Dict],
) -> List[Tuple[Dict, ConsistencyResult]]:
    """
    Check consistency for multiple figures at once.
    
    Args:
        question: User's question
        figures: List of figure dicts with 'caption', 'observable', 'metadata', 'figure_id'
    
    Returns:
        List of (figure_dict, ConsistencyResult) tuples
    """
    results = []
    
    for fig in figures:
        result = check_observable_consistency(
            question=question,
            figure_caption=fig.get('caption', ''),
            figure_observable=fig.get('observable'),
            figure_metadata=fig.get('metadata'),
            figure_id=fig.get('figure_id', 0),
        )
        results.append((fig, result))
    
    return results


def filter_consistent_figures(
    question: str,
    figures: List[Dict],
    reject_critical: bool = True,
) -> Tuple[List[Dict], List[str]]:
    """
    Filter figures to only those consistent with the question.
    
    Args:
        question: User's question
        figures: List of figure dicts
        reject_critical: If True, filter out figures with critical mismatches
    
    Returns:
        Tuple of (consistent_figures, rejection_reasons)
    """
    consistent = []
    rejections = []
    
    for fig, result in check_figures_consistency(question, figures):
        if result.severity == "critical" and reject_critical:
            rejections.append(f"Figure {fig.get('figure_id', '?')}: {result.mismatch_reason}")
        else:
            consistent.append(fig)
    
    if rejections:
        logger.warning(f"🛑 Observable guard filtered {len(rejections)} inconsistent figures")
    
    return consistent, rejections
