"""
Few-Shot Examples for HEP Terminology Q&A
High-quality question-answer pairs to guide LLM responses
"""

from typing import List, Dict, Any


# Expert-crafted Q&A examples for few-shot learning
HEP_TERMINOLOGY_QA_EXAMPLES = [
    {
        "question": "What is transverse momentum?",
        "context": """
**Source 1 - Analysis Method:**
The transverse momentum (pT) is defined as the component of particle momentum 
perpendicular to the beam axis. It is measured in GeV and calculated as 
pT = √(px² + py²) where px and py are momentum components in the transverse plane.
        """,
        "answer": """
Transverse momentum (pT) is the component of a particle's momentum that is perpendicular 
to the beam axis in a collider experiment. It is calculated as pT = √(px² + py²) where 
px and py are the momentum components in the plane transverse to the beam direction. 
Measured in GeV, pT is a crucial observable because particles from the initial beams 
have essentially zero transverse momentum, making it an excellent discriminator between 
signal and background events. High-pT particles typically indicate energetic collisions 
and are key signatures in searches for new physics phenomena like supersymmetry or 
dark matter candidates.
        """
    },
    
    {
        "question": "What does missing transverse energy mean?",
        "context": """
**Source 1 - Event Selection:**
Missing transverse energy (MET or ETmiss) is calculated from the negative vector sum 
of all detected particle transverse momenta. It indicates the presence of undetected 
particles such as neutrinos or potentially dark matter candidates.
        """,
        "answer": """
Missing transverse energy (MET or ETmiss) represents the imbalance in the total transverse 
momentum of all detected particles in a collision event. Since momentum must be conserved, 
any imbalance suggests the presence of particles that escaped detection without interacting 
with the detector, such as neutrinos or hypothetical dark matter particles. It is calculated 
as the negative vector sum: ETmiss = -Σ(pTi) where the sum runs over all detected particles. 
Measured in GeV, MET is a critical signature in searches for processes involving neutrinos 
(like W→lν decays) and beyond-Standard-Model physics. In this analysis, MET thresholds are 
used to select events with energetic invisible particles.
        """
    },
    
    {
        "question": "How does b-tagging work?",
        "context": """
**Source 1 - Object Reconstruction:**
B-jet identification (b-tagging) exploits the long lifetime of B-hadrons (cτ ≈ 450 μm). 
Algorithms reconstruct secondary vertices displaced from the primary collision point and 
analyze track impact parameters. Jets are tagged if they contain a displaced vertex 
consistent with B-hadron decay kinematics.

**Related Tables:**
  - Table 2: B-tagging efficiency vs pT (70% efficiency at medium working point)
        """,
        "answer": """
B-tagging (b-jet identification) is a technique to identify jets originating from bottom 
quarks by exploiting the characteristic long lifetime of B-hadrons (cτ ≈ 450 μm). When a 
bottom quark hadronizes into a B-meson or B-baryon, it travels several millimeters before 
decaying, creating a displaced secondary vertex. B-tagging algorithms analyze track impact 
parameters (distance of closest approach to the primary vertex) and reconstruct secondary 
vertices to identify this signature. Multiple working points are defined, balancing 
efficiency (typically 60-80%) against mis-tag rates for light-flavor jets. In this analysis, 
medium working point b-tagging (70% efficiency as shown in Table 2) is applied to identify 
top quark events, since top quarks decay almost exclusively to b-quarks (t→Wb→bℓν).
        """
    },
    
    {
        "question": "What is pseudorapidity?",
        "context": """
**Source 1 - Detector Description:**
Pseudorapidity (η) is defined as η = -ln[tan(θ/2)] where θ is the polar angle from the 
beam axis. It approximates rapidity in the high-energy limit and is approximately 
Lorentz-invariant under boosts along the beam direction. The detector covers |η| < 2.5 
for tracking and |η| < 4.9 for calorimetry.
        """,
        "answer": """
Pseudorapidity (η) is a spatial coordinate in collider physics defined as η = -ln[tan(θ/2)], 
where θ is the polar angle measured from the beam axis. It is used instead of θ because η 
is approximately Lorentz-invariant under boosts along the beam direction, making it ideal 
for describing particle directions in high-energy collisions where the collision center-of-mass 
frame may be boosted. The value η = 0 corresponds to perpendicular to the beam (θ = 90°), 
while η → ±∞ corresponds to the forward/backward directions along the beam. In this detector, 
the tracking system covers the central region |η| < 2.5, while the calorimeters extend to 
|η| < 4.9 to capture forward particles, which is crucial for accurate missing energy measurements.
        """
    },
    
    {
        "question": "What is integrated luminosity?",
        "context": """
**Source 1 - Data Sample:**
The analysis uses proton-proton collision data corresponding to an integrated luminosity 
of 138 fb⁻¹ collected at √s = 13 TeV during Run 2 of the LHC (2016-2018). The luminosity 
uncertainty is 1.6%.

**Related Figures:**
  - Figure 1: Integrated luminosity vs time (cumulative delivery)
        """,
        "answer": """
Integrated luminosity is the total number of collision opportunities provided by an 
accelerator over a given period, measured in inverse femtobarns (fb⁻¹) or inverse picobarns 
(pb⁻¹). It quantifies the size of the dataset and is calculated as ∫L dt, where L is the 
instantaneous luminosity. For a process with cross-section σ, the expected number of events 
is N = σ × ∫L dt. In this analysis, the 138 fb⁻¹ dataset from LHC Run 2 (2016-2018) at 
√s = 13 TeV represents approximately 1.38 × 10¹⁷ proton-proton collisions. This large 
dataset enables searches for rare processes and precise measurements of Standard Model 
parameters. The 1.6% luminosity uncertainty contributes to the overall systematic uncertainty 
in cross-section measurements.
        """
    },
    
    {
        "question": "What does 5 sigma significance mean?",
        "context": """
**Source 1 - Statistical Analysis:**
A 5σ significance corresponds to a p-value of 2.87 × 10⁻⁷, meaning the probability of 
observing such an excess from background fluctuations alone is less than 1 in 3.5 million. 
This is the standard threshold for claiming a discovery in particle physics.
        """,
        "answer": """
A 5σ (5-sigma) significance is the standard threshold for claiming a discovery in particle 
physics, corresponding to a statistical significance where the probability of the observed 
signal being a random background fluctuation is less than 1 in 3.5 million (p-value = 
2.87 × 10⁻⁷). The notation σ refers to standard deviations from the expected background-only 
hypothesis in a Gaussian distribution. This stringent threshold was adopted after historical 
false discoveries and is exemplified by the 2012 Higgs boson discovery, which was announced 
only after both ATLAS and CMS experiments independently observed excesses exceeding 5σ. Lower 
significance levels are used for different purposes: 3σ is considered "evidence," while 2σ 
indicates an "excess" requiring more data. In this analysis, observed excesses below 5σ are 
reported as upper limits on signal strength rather than discoveries.
        """
    }
]


def get_few_shot_examples() -> List[Dict[str, Any]]:
    """
    Get all few-shot examples for terminology Q&A
    
    Returns:
        List of example dictionaries with question, context, and answer
    """
    return HEP_TERMINOLOGY_QA_EXAMPLES


def format_few_shot_examples(examples: List[Dict[str, Any]], n: int = 2) -> str:
    """
    Format few-shot examples for inclusion in prompt
    
    Args:
        examples: List of example dictionaries
        n: Number of examples to include (default: 2)
    
    Returns:
        Formatted string for prompt
    """
    formatted = []
    
    for i, ex in enumerate(examples[:n], 1):
        formatted.append(f"""**Example {i}:**

**Question:** {ex['question']}

**Context:**
{ex['context'].strip()}

**Expert Answer:**
{ex['answer'].strip()}

{'─' * 60}
""")
    
    return "\n".join(formatted)
