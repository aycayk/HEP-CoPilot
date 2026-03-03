"""
HEP-CoPilot Q&A Demo - Simple Streamlit Interface with Sidebar
"""

import streamlit as st
import os

st.set_page_config(page_title="HEP-CoPilot", layout="wide")

# Custom CSS for white background
st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
    }
    .stMarkdown {
        color: #1a1a1a;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #1a1a1a !important;
    }
    p, li {
        color: #333333 !important;
    }
    .stRadio > label {
        color: #1a1a1a !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Q&A Data - Full Questions and Answers
# ============================================================================

BASE_PATH = "/Users/ayca.yerlikaya/hep_copilot"

data = {
    "Paper 1 - HSCP": {
        "Q1": {
            "question": "Using the HEPData numerical points, plot the observed 95% CL upper limit on cross section vs mass for gluino R-hadron, stop R-hadron, and stau. Which model gives the strongest (lowest) limit and at what mass?",
            "answer": """**Goal.** Using the **HEPData numerical points**, we plot the **observed 95% CL upper limit** on the production cross section, σ⁹⁵ₒᵦₛ, as a function of mass for three benchmark HSCP interpretations:

1. **Gluino R-hadron** (mass method)
2. **Stop R-hadron** (mass method)  
3. **Stau** (ionization method; mass-method stau curve not available in HEPData)

**Evidence (HEPData CSV files):**
- Figure6left.csv → gluino + stop (mass method, observed)
- AppendixFigure16left.csv → stau (ionization method, observed)

**Strongest (Minimum) Observed Limits (from the plotted HEPData points):**

| Model | Mass [GeV] | σ⁹⁵ₒᵦₛ [pb] | σ⁹⁵ₒᵦₛ [fb] | Method |
|-------|------------|--------------|--------------|--------|
| **Gluino R-hadron** | 1000 | 3.5 × 10⁻⁴ | 0.35 | mass method |
| **Stop R-hadron** | 1200 | 2.8 × 10⁻⁴ | 0.28 | mass method |
| **Stau** | 1029 | 1.1 × 10⁻⁴ | 0.11 | ionization method |

**Unit conversion:** 1 pb = 1000 fb. So, e.g. 3.5 × 10⁻⁴ pb = 0.35 fb.

**How to interpret this correctly (physics-safe, presentation-ready):**
- These curves are **observed upper limits** on σ × BR for specific HSCP benchmark models
- A **smaller** σ⁹⁵ₒᵦₛ means the analysis sets a **more stringent upper bound**
- **Important caveat:** "strongest limit point" is *not automatically* "strongest mass exclusion." To claim an exclusion, one must compare the observed limit to the **theory production cross section** (exclusion when σ⁹⁵ₒᵦₛ < σₜₕₑₒᵣᵧ).""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/p1_q1_xsec_limits_updated.html"
        },
        "Q2": {
            "question": "Explain the physical meaning of the pixel-only ionization discriminant Fⁱ_Pixels > 0.3 cut used in the HSCP selection. Why does this requirement suppress SM backgrounds?",
            "answer": """**Fⁱ_Pixels** is a **pixel-only ionization discriminant** constructed from the pattern of dE/dx measurements in the pixel detector. While HSCPs tend to have larger ionization than minimum-ionizing particles (MIPs), the specific role of the requirement

**Fⁱ_Pixels > 0.3**

in this analysis is primarily **track-quality / measurement integrity**.

**What the cut actually enforces:**

In the CMS pixel detector, some tracks can exhibit pathological ionization patterns due to:
- **Truncated clusters** (charge loss at sensor/module edges)
- **Broken clusters** (dead regions / readout effects)
- Imperfect charge collection or hit fragmentation

These effects can distort the ionization estimator and mimic abnormal dE/dx behavior. Requiring Fⁱ_Pixels > 0.3 acts as a **cleaning selection** that rejects such problematic tracks and ensures that the pixel dE/dx information used in the analysis is reliable.

**Why it suppresses background:**

The dominant background in HSCP searches comes from ordinary SM tracks with occasional detector-induced anomalies in dE/dx reconstruction. By removing tracks with truncated/broken pixel clusters, this requirement strongly reduces:
- Mis-measured ionization tails in the SM background
- Fake HSCP-like candidates produced by reconstruction artifacts

**Key takeaway:**

Even though ionization physics (Bethe-Bloch) motivates HSCP discrimination, the specific selection Fⁱ_Pixels > 0.3 is best interpreted as a **robustness / quality cut** that protects the analysis against detector-induced ionization mismeasurement.""",
            "plot": None
        }
    },
    "Paper 2 - LLP": {
        "Q1": {
            "question": "Plot the 95% CL lower limit on mₛ vs cτ₀ for S → bb̄ and S → dd̄. Identify the least sensitive lifetime region.",
            "answer": """Using the HEPData observed curves for S → bb̄ and S → dd̄, we plot the 95% CL lower limit on mₛ versus the proper decay length cτ₀. The sensitivity shows a clear **U-shaped dependence** on lifetime. The least sensitive region corresponds to the minimum of the observed mₛ lower-limit curve:

- **S → bb̄**: minimum at cτ₀ ≈ **10 mm** with mₛ⁹⁵ ≈ **19.7 GeV**
- **S → dd̄**: minimum at cτ₀ ≈ **20 mm** with mₛ⁹⁵ ≈ **18.9 GeV**

**Interpretation:** At very small cτ₀, decays look prompt and fail displaced selections; at very large cτ₀, many decays occur outside the tracker, reducing acceptance. The weakest mass reach appears where these effects balance, around **cτ₀ ~ 10–20 mm**.""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/p2_q1_mass_vs_ctau.html"
        },
        "Q2": {
            "question": "Extract observed vs expected event counts in the highest g_displaced bin from Figure 5. Is there an excess or deficit?",
            "answer": """From HEPData Figure 5 (highest g_displaced bin, bin 6: 0.9996 < g_displaced < 1):

| Quantity | Value |
|----------|-------|
| **Observed** | **0.66 events** |
| **Expected** | **1.00 events** |
| **Δ (Obs − Exp)** | **−0.34 events** |

**Interpretation:**

The observed count (0.66) is **below** the expected background (1.00), indicating a slight **deficit** rather than an excess. This is consistent with no signal and contributes to setting an upper limit rather than suggesting new physics.

The highest g_displaced bin represents the most "LLP-like" region where signal would be most prominent — the deficit here strengthens the exclusion limits.""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/p2_q2_data_vs_bkg.html"
        }
    },
    "Paper 3 - RPV/SYY": {
        "Q1": {
            "question": "Extract the observed cross section limit at m_stop = 800 GeV for the RPV 2ℓ channel. Compare to theory prediction.",
            "answer": """**Paper 3** (arXiv:2506.08825v2), RPV 2ℓ channel — using HEPData cross-section limit points:

At m_stop = 800 GeV, the observed 95% CL upper limit is:

- **Observed:** σ⁹⁵ₒᵦₛ(800) ≈ **0.906 pb**
- **Theory (NLO+NLL):** σₜₕ(800) ≈ **0.0326 pb**
- **Ratio:** σ⁹⁵ₒᵦₛ / σₜₕ ≈ **27.8**

**Interpretation:** Since σ⁹⁵ₒᵦₛ(800) > σₜₕ(800), the **800 GeV stop mass point is not excluded** in the RPV 2ℓ interpretation. Quantitatively, an **O(30) improvement** in cross-section sensitivity would be needed (at fixed theory prediction) to reach exclusion at this mass.

*Evidence: HEPData file "Cross section limits vs m_stop (RPV 2ℓ channel)", observed + theory columns.*""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/p3_q1_rpv2l_limit.html"
        },
        "Q2": {
            "question": "Compare observed cross section limits vs m_stop between SYY 1ℓ and RPV 1ℓ channels. Which provides stronger limits?",
            "answer": """Using the HEPData numerical points, we compare the **observed 95% CL upper limits** on the stop pair-production cross section as a function of m_stop for the **SYY 1ℓ** and **RPV 1ℓ** channels. Since lower cross-section upper limits correspond to stronger exclusions, the channel with the lower curve provides better sensitivity.

Across the full scanned mass range, the **SYY 1ℓ curve lies systematically below the RPV 1ℓ curve**, indicating that **SYY 1ℓ yields generally stronger observed limits** than RPV 1ℓ.

A simple quantitative summary can be obtained by evaluating the ratio:

**σ⁹⁵ₒᵦₛ(SYY 1ℓ) / σ⁹⁵ₒᵦₛ(RPV 1ℓ)**

At representative masses, the ratios are:
- **600 GeV:** SYY/RPV ≈ 0.23
- **800 GeV:** SYY/RPV ≈ 0.14
- **1000 GeV:** SYY/RPV ≈ 0.07

This means that **SYY 1ℓ improves sensitivity by roughly ~4×, ~7×, and ~14×** at 600, 800, and 1000 GeV respectively (relative to RPV 1ℓ).

**Conclusion:** Based purely on the observed limit curves, **SYY 1ℓ provides the stronger limits** over most of the stop mass range, while the RPV 1ℓ limits remain comparatively flat and weaker at high mass.""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/p3_q2_syy_vs_rpv.html"
        }
    },
    "Cross-Paper": {
        "Q1": {
            "question": "Overlay observed 95% CL cross section limits from Paper 1 (gluino HSCP) and Paper 3 (stop RPV 2ℓ) on same plot. Compare scales.",
            "answer": """Using the HEPData numerical points, we overlay the **observed 95% CL upper limits** from:
- **Paper 1:** gluino HSCP R-hadron (σ upper limit)
- **Paper 3:** stop RPV 2ℓ (σ × BR upper limit)

**Scale comparison (purely from the curves)**

- HSCP gluino limits (1000–2600 GeV) sit at:
  σ⁹⁵ₒᵦₛ ~ O(10⁻⁴) pb  (~0.1–1 fb)
- RPV stop 2ℓ limits (300–1250 GeV) sit at:
  (σ × BR)⁹⁵ₒᵦₛ ~ O(10⁻¹) pb

➡ Therefore, **numerically**, the HSCP gluino analysis reaches limits that are approximately **~10³** times smaller in cross-section scale than the stop RPV 2ℓ channel.

**Why this does *not* imply "HSCP is 1000× better physics-wise"**

This is a **cross-paper scale comparison**, not a model-to-model exclusion comparison, because:
1. **Different observables:** σ vs σ × BR
2. **Different signal topologies:** HSCP gives a clean, highly distinctive signature (high dE/dx + delayed ToF), while RPV relies on multi-object reconstruction with lower acceptance.
3. **Different parameter scans & mass ranges** (no common mass overlap)

**Correct exclusion metric**

A meaningful exclusion comparison requires the ratio: **σ⁹⁵ₒᵦₛ / σₜₕₑₒᵣᵧ** since exclusion only happens when this ratio < 1.""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/x_q1_gluino_vs_rpv_stop.html"
        },
        "Q2": {
            "question": "Classify all three papers by lifetime regime (prompt/displaced/detector-stable) and final state signature.",
            "answer": """These three searches provide **complementary coverage across LLP lifetimes**: Paper 3 targets **prompt decays** reconstructed with standard objects (jets/leptons) and multivariate/ABCD methods; Paper 2 is optimized for **intermediate lifetimes**, where secondary vertices and displaced jets yield strong background suppression; Paper 1 addresses the **detector-stable regime**, where charged long-lived particles traverse the detector as HSCPs, producing **enhanced ionization and delayed ToF**.

Importantly, a potential **coverage gap** remains for scenarios with **displaced charged tracks** (neither prompt-object searches nor fully-stable HSCP selections are optimal), motivating dedicated displaced-track strategies.

| Paper | arXiv | Target lifetime regime | Typical cτ scale | Dominant signature |
|-------|-------|------------------------|------------------|-------------------|
| **Paper 3** | 2506.08825v2 | Prompt | cτ ≲ 1 mm | Prompt jets ± leptons, NN/ABCD tagging |
| **Paper 2** | 2409.10806v2 | Displaced | mm → m | Displaced vertices / jets, g_displaced |
| **Paper 1** | 2410.09164v2 | Detector-stable | cτ ≳ few–10 m | HSCP tracks, dE/dx + ToF (β < 1) |""",
            "plot": f"{BASE_PATH}/outputs/qa_tests/x_q1_coverage_map.html"
        },
        "Q3": {
            "question": "Compare Paper 2 lifetime sensitivity with Paper 1 stable regime. Identify complementarity and gaps.",
            "answer": """**Paper 2** (LLP, displaced jets/vertices) and **Paper 1** (HSCP, detector-stable charged tracks) probe *different lifetime regimes* and are therefore **strongly complementary**:

| Analysis | Optimal lifetime regime | What drives sensitivity |
|----------|------------------------|------------------------|
| Paper 2: LLP (H → SS) | cτ ~ mm → O(m) | displaced jets / displaced vertices (tracker-based LLP taggers) |
| Paper 1: HSCP | cτ ≫ detector size (≳ few–10 m) | long-lived charged track with high dE/dx + delayed ToF |

**Complementarity**

- **Short/intermediate lifetimes:** LLP decays inside tracker → displaced reconstruction is maximally efficient (Paper 2).
- **Very long lifetimes:** particle behaves as stable charged object → HSCP selections dominate (Paper 1).

**Coverage gap (transition region)**

A natural gap appears around **cτ ~ 1–10 m**:
- Too long for **tracker DV** (decays start occurring in calorimeter / muon system)
- Too short to look like a **fully stable HSCP** (track may terminate or lose HSCP-like signature)

This motivates dedicated searches targeting this regime, e.g. **calorimeter timing ("delayed jets")**, **muon-system displaced vertices**, or **disappearing/short tracks**.""",
            "plot": f"{BASE_PATH}/outputs/qa_tests/x_q3_hscp_vs_llp.html"

        },
        "Q4": {
            "question": "Identify coverage gaps in lifetime and signatures. Propose 2-3 search strategies for missing regions.",
            "answer": """**Coverage summary**

| Regime | Proper decay length (cτ) | Covered by | Comment |
|--------|--------------------------|------------|---------|
| Prompt | cτ ≲ 1 mm | Paper 3 | Standard jets/leptons; prompt reconstruction |
| Displaced (tracker) | 1 mm – 1 m | Paper 2 | DV / displaced jets strongest at few–10 cm |
| Calorimeter / muon onset | **1 – 10 m** | — | ❌ **Major lifetime coverage gap** |
| Detector-stable | ≥ O(10 m) | Paper 1 | HSCP (high dE/dx + ToF) |

**Key gap: "calorimeter lifetime" (cτ ~ 1–10 m)**

This transition region is difficult because decays occur **outside efficient tracker DV reconstruction** but **before** the LLP behaves like a stable HSCP track.

**Proposed strategies to fill missing regions**

**(1) Delayed jets using precision timing (ECAL/HCAL/MTD)**
- Target: cτ ~ 1–10 m
- Observable: jet time-of-arrival Δt ≳ O(ns) + MET

**(2) Muon-system displaced vertices / clusters**
- Target: cτ ~ few m → tens of m
- Observable: displaced activity reconstructed in CSC/DT, possibly with tracker stubs

**(3) Emerging jets / track-radial profile searches (signature gap)**
- Target: cτ ~ mm–10 cm, hidden-valley/dark-QCD topologies
- Observable: jets with tracks "appearing" at displaced radii rather than the IP""",
            "plot": f"{BASE_PATH}/outputs/comprehensive_qa/x_q4_coverage_map.html"
        }
    }
}

# ============================================================================
# Sidebar - Section Selection
# ============================================================================

st.sidebar.title("🔬 HEP-CoPilot Q&A")
st.sidebar.markdown("---")

section = st.sidebar.radio(
    "Select Section:",
    list(data.keys()),
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**3 CMS Papers | 10 Questions**")

# ============================================================================
# Main Content
# ============================================================================

st.title(f"📄 {section}")
st.markdown("---")

section_data = data[section]
questions_list = list(section_data.keys())

# Question buttons
cols = st.columns(len(questions_list))

for i, q_key in enumerate(questions_list):
    if cols[i].button(f"📝 {q_key}", key=f"btn_{section}_{q_key}", use_container_width=True):
        st.session_state["selected_question"] = f"{section}_{q_key}"

# Check if a question is selected
if "selected_question" in st.session_state:
    selected_key = st.session_state["selected_question"]
    if selected_key.startswith(section):
        q_key = selected_key.replace(f"{section}_", "")
        if q_key in section_data:
            q_data = section_data[q_key]
            st.markdown("---")
            # Sayfayı ikiye böl: sol metin, sağ grafik
            left_col, right_col = st.columns([1.2, 1])
            with left_col:
                st.markdown("### ❓ Question")
                st.info(q_data["question"])
                st.markdown("### 📊 Answer")
                st.markdown(q_data["answer"])
            with right_col:
                if q_data["plot"]:
                    st.markdown("### 🖼️ Plot")
                    plot_path = q_data["plot"]
                    if os.path.exists(plot_path):
                        with open(plot_path, 'r', encoding='utf-8') as f:
                            html_content = f.read()
                        st.components.v1.html(html_content, height=500, scrolling=True)
                    st.markdown("**File path:**")
                    st.code(f"file://{plot_path}", language=None)
