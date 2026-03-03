# utils/physics_intent.py
"""
Physics-aware intent parsing for HEP Co-Scientist.

This module provides structured intent classification that goes beyond
simple keyword matching to understand:
- What observable is being asked about (limit, efficiency, exclusion)
- What dimensionality (1D vs 2D)
- What parameters are involved (mass, lifetime, cross-section)
- What evidence types are required (figure, table, text)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any


class ObservableType(str, Enum):
    """Physics observable categories."""
    LIMIT_1D = "limit_1d"           # 95% CL upper limit vs single parameter
    LIMIT_2D = "limit_2d"           # 2D exclusion contour
    EXCLUSION = "exclusion"          # Excluded parameter region
    EFFICIENCY = "efficiency"        # Selection/reconstruction efficiency
    ACCEPTANCE = "acceptance"        # Geometric/kinematic acceptance
    CROSS_SECTION = "cross_section"  # Theory or measured σ
    BRANCHING_RATIO = "branching_ratio"
    YIELD = "yield"                  # Event counts
    BACKGROUND = "background"        # Background estimation
    SYSTEMATIC = "systematic"        # Systematic uncertainty
    KINEMATIC = "kinematic"          # pT, η, φ distributions
    OTHER = "other"


class ParameterType(str, Enum):
    """Physics parameter types."""
    MASS = "mass"                    # Particle mass (GeV)
    LIFETIME = "lifetime"            # Proper lifetime (ns, mm)
    CTAU = "ctau"                    # cτ (mm, m)
    COUPLING = "coupling"            # Coupling constant
    CROSS_SECTION = "cross_section"  # σ (fb, pb)
    BRANCHING_RATIO = "branching_ratio"
    PT = "pt"                        # Transverse momentum
    ETA = "eta"                      # Pseudorapidity
    PHI = "phi"                      # Azimuthal angle
    ENERGY = "energy"                # √s or E
    OTHER = "other"


class FigureType(str, Enum):
    """Expected figure types for retrieval matching."""
    LIMIT_1D_BAND = "limit_1d_band"
    LIMIT_1D_LINES = "limit_1d_lines"
    LIMIT_1D_OBSERVED_ONLY = "limit_1d_observed_only"
    EXCLUSION_2D = "exclusion_2d"
    EFFICIENCY = "efficiency"
    ACCEPTANCE = "acceptance"
    DISTRIBUTION = "distribution"
    SCAN_FIXED_MASS = "scan_fixed_mass"
    THEORY_XSEC = "theory_xsec"
    OTHER = "other"


@dataclass
class EvidenceNeeds:
    """What evidence types are required to answer the question."""
    figure: bool = False
    table: bool = False
    text: bool = False
    
    # More specific requirements
    figure_type: Optional[FigureType] = None
    requires_plot_generation: bool = False  # Must produce a plot, not just retrieve
    requires_numeric_extraction: bool = False  # Must extract numbers from figure
    requires_band_interpretation: bool = False  # Must interpret ±1σ/±2σ bands
    requires_observed_vs_expected: bool = False  # Must compare obs vs exp
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "figure": self.figure,
            "table": self.table,
            "text": self.text,
            "figure_type": self.figure_type.value if self.figure_type else None,
            "requires_plot_generation": self.requires_plot_generation,
            "requires_numeric_extraction": self.requires_numeric_extraction,
            "requires_band_interpretation": self.requires_band_interpretation,
            "requires_observed_vs_expected": self.requires_observed_vs_expected,
        }


@dataclass
class ExtractedParameter:
    """A physics parameter extracted from the question."""
    param_type: ParameterType
    value: Optional[float] = None
    unit: Optional[str] = None
    range_min: Optional[float] = None
    range_max: Optional[float] = None
    raw_text: str = ""


@dataclass
class PhysicsIntent:
    """
    Structured physics intent parsed from user question.
    
    This replaces the simple string-based intent with a rich
    physics-aware representation.
    """
    # Core classification
    observable: ObservableType = ObservableType.OTHER
    dimensionality: int = 1  # 1 or 2
    confidence: float = 0.5
    
    # Parameters involved
    target_parameters: List[ExtractedParameter] = field(default_factory=list)
    
    # Evidence requirements (critical for routing)
    evidence: EvidenceNeeds = field(default_factory=EvidenceNeeds)
    
    # Physics context
    physics_process: Optional[str] = None  # e.g., "stop pair production", "HSCP"
    model: Optional[str] = None  # e.g., "RPV SUSY", "Split SUSY"
    
    # Explicit references
    explicit_figure_ref: Optional[int] = None  # "Figure 3" → 3
    explicit_table_ref: Optional[int] = None   # "Table 2" → 2
    
    # Raw intent string (backwards compatibility)
    legacy_intent: str = "other"
    
    # Reasoning for debugging
    reasoning: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "observable": self.observable.value,
            "dimensionality": self.dimensionality,
            "confidence": self.confidence,
            "target_parameters": [
                {
                    "type": p.param_type.value,
                    "value": p.value,
                    "unit": p.unit,
                    "range": [p.range_min, p.range_max] if p.range_min else None,
                    "raw": p.raw_text,
                }
                for p in self.target_parameters
            ],
            "evidence": self.evidence.to_dict(),
            "physics_process": self.physics_process,
            "model": self.model,
            "explicit_figure_ref": self.explicit_figure_ref,
            "explicit_table_ref": self.explicit_table_ref,
            "legacy_intent": self.legacy_intent,
            "reasoning": self.reasoning,
        }
    
    @property
    def requires_figure(self) -> bool:
        """Convenience: does this question require figure evidence?"""
        return self.evidence.figure
    
    @property
    def requires_plot(self) -> bool:
        """Does this question require generating/showing a plot?"""
        return self.evidence.requires_plot_generation
    
    @property
    def is_graph_question(self) -> bool:
        """Is this fundamentally a graph-interpretation question?"""
        graph_observables = {
            ObservableType.LIMIT_1D,
            ObservableType.LIMIT_2D,
            ObservableType.EXCLUSION,
            ObservableType.EFFICIENCY,
            ObservableType.ACCEPTANCE,
        }
        return self.observable in graph_observables


# ═══════════════════════════════════════════════════════════════════════════
# PATTERN DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

# Mass patterns: "500 GeV", "1 TeV", "m=200", "mass of 300 GeV"
MASS_PATTERNS = [
    re.compile(r"(\d+(?:\.\d+)?)\s*(GeV|TeV|MeV)", re.I),
    re.compile(r"m\s*[=≈~]\s*(\d+(?:\.\d+)?)\s*(GeV|TeV)?", re.I),
    re.compile(r"mass\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(GeV|TeV)?", re.I),
    re.compile(r"(\d+)\s*-?\s*GeV", re.I),
]

# Lifetime patterns: "1 ns", "10 mm", "cτ = 100 mm"
LIFETIME_PATTERNS = [
    re.compile(r"c[τt]\s*[=≈~]?\s*(\d+(?:\.\d+)?)\s*(mm|m|cm|ns|μs)?", re.I),
    re.compile(r"lifetime\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(ns|ps|mm|m)?", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*(ns|ps)\s+lifetime", re.I),
]

# Figure reference: "figure 3", "Fig. 5", "figure 2 left"
FIGURE_REF = re.compile(r"(?:figure|fig\.?)\s*(\d+)(?:\s*(left|right|top|bottom|[a-d]))?", re.I)

# Table reference: "table 2", "Tab. 1"
TABLE_REF = re.compile(r"(?:table|tab\.?)\s*(\d+)", re.I)

# Observable triggers
LIMIT_TRIGGERS = [
    "95% cl", "upper limit", "limit", "üst limit", "excluded",
    "exclusion", "constrain", "bound", "rule out", "ruled out"
]
EFFICIENCY_TRIGGERS = ["efficiency", "selection efficiency", "trigger efficiency", "reconstruction efficiency"]
ACCEPTANCE_TRIGGERS = ["acceptance", "geometric acceptance", "kinematic acceptance", "fiducial"]
XSEC_TRIGGERS = ["cross section", "cross-section", "σ", "production rate", "kesit"]
YIELD_TRIGGERS = ["yield", "event count", "number of events", "n_events"]

# 2D triggers
TWO_D_TRIGGERS = ["two-dimensional", "two dimensional", "2d", "contour", "heatmap", "plane", "vs", "versus"]

# Band interpretation triggers
BAND_TRIGGERS = ["1σ", "2σ", "1 sigma", "2 sigma", "±1σ", "±2σ", "band", "uncertainty band", "s.d."]

# Observed vs expected triggers  
OBS_EXP_TRIGGERS = ["observed", "expected", "obs vs exp", "obs/exp", "data vs mc", "compare"]

# Physics process patterns
PROCESS_PATTERNS = {
    "stop": re.compile(r"stop|squark|\~t|\\tilde\{t\}", re.I),
    "gluino": re.compile(r"gluino|\~g|\\tilde\{g\}", re.I),
    "hscp": re.compile(r"hscp|heavy.*stable.*charged|heavy.*charged.*particle", re.I),
    "llp": re.compile(r"llp|long.?lived|displaced|dark.*photon", re.I),
    "higgs": re.compile(r"higgs|h\s*→|h->", re.I),
    "susy": re.compile(r"susy|supersymmetr|rpv|split.?susy|mssm", re.I),
}

# TEXT-ONLY question triggers (methodology, definitions, structure)
# These should NOT route to figure_interpretation even if they mention limits
TEXT_ONLY_TRIGGERS = [
    "which section", "what section", "where in the paper",
    "how is .* defined", "how do you define", "definition of",
    "what methodology", "what method", "how is .* calculated",
    "systematic uncertainties", "background estimation",
    "what does .* mean", "explain", "describe the",
    "signal region", "control region", "selection criteria",
    "what is the difference between", "compare the methods",
    "cls method", "asymptotic", "frequentist", "bayesian",
]

# Compile text-only patterns
TEXT_ONLY_PATTERNS = [re.compile(p, re.I) for p in TEXT_ONLY_TRIGGERS]


# ═══════════════════════════════════════════════════════════════════════════
# INTENT PARSER
# ═══════════════════════════════════════════════════════════════════════════

def parse_physics_intent(question: str) -> PhysicsIntent:
    """
    Parse a user question into a structured PhysicsIntent.
    
    This is the main entry point for physics-aware intent classification.
    """
    q = (question or "").strip()
    q_lower = q.lower()
    
    intent = PhysicsIntent()
    reasoning_parts = []
    
    # ─────────────────────────────────────────────────────────────────────
    # 1. Extract explicit references
    # ─────────────────────────────────────────────────────────────────────
    fig_match = FIGURE_REF.search(q)
    if fig_match:
        intent.explicit_figure_ref = int(fig_match.group(1))
        reasoning_parts.append(f"Explicit figure reference: Figure {intent.explicit_figure_ref}")
    
    table_match = TABLE_REF.search(q)
    if table_match:
        intent.explicit_table_ref = int(table_match.group(1))
        reasoning_parts.append(f"Explicit table reference: Table {intent.explicit_table_ref}")
    
    # ─────────────────────────────────────────────────────────────────────
    # 2. Extract physics parameters
    # ─────────────────────────────────────────────────────────────────────
    # Mass
    for pattern in MASS_PATTERNS:
        match = pattern.search(q)
        if match:
            value = float(match.group(1))
            unit = match.group(2) if len(match.groups()) > 1 else "GeV"
            if unit and unit.lower() == "tev":
                value *= 1000
                unit = "GeV"
            intent.target_parameters.append(ExtractedParameter(
                param_type=ParameterType.MASS,
                value=value,
                unit=unit or "GeV",
                raw_text=match.group(0),
            ))
            reasoning_parts.append(f"Mass parameter: {value} {unit or 'GeV'}")
            break
    
    # Lifetime / cτ
    for pattern in LIFETIME_PATTERNS:
        match = pattern.search(q)
        if match:
            value = float(match.group(1))
            unit = match.group(2) if len(match.groups()) > 1 else "mm"
            intent.target_parameters.append(ExtractedParameter(
                param_type=ParameterType.CTAU,
                value=value,
                unit=unit or "mm",
                raw_text=match.group(0),
            ))
            reasoning_parts.append(f"Lifetime parameter: {value} {unit or 'mm'}")
            break
    
    # ─────────────────────────────────────────────────────────────────────
    # 3. Check for TEXT-ONLY questions first (before observable detection)
    # ─────────────────────────────────────────────────────────────────────
    is_text_only_question = any(p.search(q) for p in TEXT_ONLY_PATTERNS)
    
    if is_text_only_question:
        intent.observable = ObservableType.OTHER
        intent.legacy_intent = "other"
        intent.evidence = EvidenceNeeds(text=True, figure=False, table=False)
        reasoning_parts.append("Text-only question detected (methodology/definition)")
        
        # Still extract any explicit table references
        if intent.explicit_table_ref is not None:
            intent.evidence.table = True
            reasoning_parts.append("Table also needed (explicit reference)")
        
        intent.confidence = 0.8
        intent.reasoning = "; ".join(reasoning_parts)
        return intent
    
    # ─────────────────────────────────────────────────────────────────────
    # 4. Determine observable type (only if not text-only)
    # ─────────────────────────────────────────────────────────────────────
    if any(t in q_lower for t in EFFICIENCY_TRIGGERS):
        intent.observable = ObservableType.EFFICIENCY
        intent.legacy_intent = "efficiency"
        reasoning_parts.append("Observable: efficiency (keyword match)")
    
    elif any(t in q_lower for t in ACCEPTANCE_TRIGGERS):
        intent.observable = ObservableType.ACCEPTANCE
        intent.legacy_intent = "efficiency"  # Similar treatment
        reasoning_parts.append("Observable: acceptance (keyword match)")
    
    elif any(t in q_lower for t in LIMIT_TRIGGERS):
        # Check 1D vs 2D
        if any(t in q_lower for t in TWO_D_TRIGGERS):
            intent.observable = ObservableType.LIMIT_2D
            intent.dimensionality = 2
            intent.legacy_intent = "exclusion_2d"
            reasoning_parts.append("Observable: 2D limit/exclusion (keyword match)")
        else:
            intent.observable = ObservableType.LIMIT_1D
            intent.dimensionality = 1
            intent.legacy_intent = "limit_1d"
            reasoning_parts.append("Observable: 1D limit (keyword match)")
    
    elif any(t in q_lower for t in XSEC_TRIGGERS):
        intent.observable = ObservableType.CROSS_SECTION
        intent.legacy_intent = "other"
        reasoning_parts.append("Observable: cross-section (keyword match)")
    
    elif any(t in q_lower for t in YIELD_TRIGGERS):
        intent.observable = ObservableType.YIELD
        intent.legacy_intent = "other"
        reasoning_parts.append("Observable: yield/event count (keyword match)")
    
    # ─────────────────────────────────────────────────────────────────────
    # 5. Determine evidence requirements
    # ─────────────────────────────────────────────────────────────────────
    evidence = EvidenceNeeds()
    
    # Graph-based questions REQUIRE figure evidence
    if intent.is_graph_question:
        evidence.figure = True
        evidence.requires_plot_generation = True
        reasoning_parts.append("Evidence: figure REQUIRED (graph-based question)")
        
        # Map observable to expected figure type
        if intent.observable == ObservableType.LIMIT_1D:
            evidence.figure_type = FigureType.LIMIT_1D_BAND
        elif intent.observable == ObservableType.LIMIT_2D:
            evidence.figure_type = FigureType.EXCLUSION_2D
        elif intent.observable == ObservableType.EFFICIENCY:
            evidence.figure_type = FigureType.EFFICIENCY
        elif intent.observable == ObservableType.ACCEPTANCE:
            evidence.figure_type = FigureType.ACCEPTANCE
    
    # Explicit figure reference requires figure
    if intent.explicit_figure_ref is not None:
        evidence.figure = True
        evidence.requires_plot_generation = True
        reasoning_parts.append("Evidence: figure REQUIRED (explicit reference)")
    
    # Explicit table reference requires table
    if intent.explicit_table_ref is not None:
        evidence.table = True
        reasoning_parts.append("Evidence: table REQUIRED (explicit reference)")
    
    # Numeric extraction from graph
    if intent.target_parameters and intent.is_graph_question:
        evidence.requires_numeric_extraction = True
        reasoning_parts.append("Evidence: numeric extraction required (parameter query)")
    
    # Band interpretation
    if any(t in q_lower for t in BAND_TRIGGERS):
        evidence.requires_band_interpretation = True
        evidence.figure = True
        evidence.requires_plot_generation = True
        reasoning_parts.append("Evidence: band interpretation required")
    
    # Observed vs expected comparison
    if any(t in q_lower for t in OBS_EXP_TRIGGERS):
        evidence.requires_observed_vs_expected = True
        if intent.is_graph_question:
            evidence.figure = True
            evidence.requires_plot_generation = True
        reasoning_parts.append("Evidence: observed vs expected comparison")
    
    # Text is often helpful as context
    evidence.text = True
    
    intent.evidence = evidence
    
    # ─────────────────────────────────────────────────────────────────────
    # 6. Extract physics process / model
    # ─────────────────────────────────────────────────────────────────────
    for process_name, pattern in PROCESS_PATTERNS.items():
        if pattern.search(q):
            intent.physics_process = process_name
            reasoning_parts.append(f"Physics process: {process_name}")
            break
    
    # ─────────────────────────────────────────────────────────────────────
    # 7. Compute confidence
    # ─────────────────────────────────────────────────────────────────────
    confidence = 0.5
    if intent.observable != ObservableType.OTHER:
        confidence += 0.2
    if intent.target_parameters:
        confidence += 0.1
    if intent.physics_process:
        confidence += 0.1
    if intent.explicit_figure_ref or intent.explicit_table_ref:
        confidence += 0.1
    intent.confidence = min(confidence, 1.0)
    
    # ─────────────────────────────────────────────────────────────────────
    # 8. Compile reasoning
    # ─────────────────────────────────────────────────────────────────────
    intent.reasoning = "; ".join(reasoning_parts) if reasoning_parts else "No specific physics triggers found"
    
    return intent


# ═══════════════════════════════════════════════════════════════════════════
# BACKWARDS COMPATIBILITY
# ═══════════════════════════════════════════════════════════════════════════

def infer_intent(question: str) -> str:
    """
    Legacy interface: returns simple string intent.
    
    Use parse_physics_intent() for full structured intent.
    """
    pi = parse_physics_intent(question)
    return pi.legacy_intent
