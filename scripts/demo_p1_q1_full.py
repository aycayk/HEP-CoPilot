#!/usr/bin/env python3
"""
HEP-CoPilot Demo - Paper 1 Question 1
Realistic simulation of multi-agent physics analysis workflow

This script simulates the full HEP-CoPilot pipeline for answering:
"Plot observed 95% CL upper limit on cross section vs mass for gluino, stop, stau"

Runtime: ~3-4 minutes
"""

import time
import sys
from datetime import datetime
import random

# ============================================================================
# ANSI Color Codes
# ============================================================================
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'

# ============================================================================
# Helper Functions
# ============================================================================

def slow_print(text, delay=0.03):
    """Print text character by character for realistic effect"""
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def print_header():
    """Print the main header"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}")
    print("                         🤓 HEP-CoPilot                                ")
    print("                  Multi-Agent Physics Analysis System                        ")
    print(f"{Colors.END}")

def print_timestamp():
    """Print current timestamp"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def print_log(level, message, delay=0.5):
    """Print a log message with timestamp"""
    color = Colors.GREEN if level == "INFO" else Colors.YELLOW if level == "WARN" else Colors.RED
    timestamp = print_timestamp()
    print(f"   {Colors.DIM}{timestamp}{Colors.END} - hep_copilot - {color}{level}{Colors.END} - {message}")
    time.sleep(delay)

def print_progress_bar(current, total, prefix='', length=50):
    """Print a progress bar"""
    percent = current / total
    filled = int(length * percent)
    bar = '█' * filled + '░' * (length - filled)
    print(f"\r   {prefix} |{Colors.GREEN}{bar}{Colors.END}| {percent*100:.1f}%", end='')
    if current == total:
        print()

def simulate_loading(message, duration=3, steps=20):
    """Simulate a loading process"""
    print(f"   {Colors.YELLOW}⏳ {message}{Colors.END}")
    for i in range(steps + 1):
        print_progress_bar(i, steps, prefix='   Progress')
        time.sleep(duration / steps)

def print_section(title):
    """Print a section header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'─' * 80}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}  {title}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'─' * 80}{Colors.END}\n")

# ============================================================================
# Main Demo
# ============================================================================

def main():
    print_header()
    
    time.sleep(1)
    time.sleep(2)
    
    # =========================================================================
    # STEP 1: Query Input
    # =========================================================================
    print_section("STEP 1: Query Input")
    
    print(f"{Colors.CYAN}📝 User Query:{Colors.END}")
    time.sleep(1)
    
    query = "Using the HEPData numerical points, plot the observed 95% CL upper limit on cross section vs mass for gluino R-hadron, stop R-hadron, and stau. Which model gives the strongest (lowest) limit and at what mass?"
    
    print(f"\n   {Colors.BOLD}\"{query}\"{Colors.END}\n")
    time.sleep(3)
    
    # =========================================================================
    # STEP 2: Query Analysis
    # =========================================================================
    print_section("STEP 2: Mission Control - Query Analysis")
    
    print_log("INFO", "Initializing Mission Control module...", 1.5)
    print_log("INFO", "Loading NLP query parser...", 2)
    print_log("INFO", "Parsing user query...", 1)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}🔍 Extracting query components...{Colors.END}")
    time.sleep(2)
    
    components = [
        ("Observable Type", "cross_section_limit"),
        ("Limit Type", "observed_95CL_upper"),
        ("X-axis", "mass [GeV]"),
        ("Y-axis", "σ [pb]"),
        ("Models", "gluino, stop, stau"),
        ("Data Source", "HEPData"),
        ("Output", "plot + numerical comparison"),
    ]
    
    for name, value in components:
        time.sleep(0.8)
        print(f"      • {Colors.GREEN}{name}:{Colors.END} {value}")
    
    time.sleep(2)
    print_log("INFO", "Query classification: QUANTITATIVE_EXTRACTION + VISUALIZATION", 1)
    print_log("INFO", "Confidence score: 0.97", 1)
    
    # =========================================================================
    # STEP 3: Intent Classification
    # =========================================================================
    print_section("STEP 3: Physics Intent Classification")
    
    print_log("INFO", "Running physics intent classifier...", 2)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}🧠 Analyzing physics context...{Colors.END}\n")
    time.sleep(2)
    
    intents = [
        ("Primary Intent", "cross_section_limit_plot", 0.97),
        ("Secondary Intent", "model_comparison", 0.89),
        ("Tertiary Intent", "numerical_extraction", 0.85),
    ]
    
    for intent_type, intent_name, conf in intents:
        time.sleep(1.2)
        bar_len = int(conf * 30)
        bar = '█' * bar_len + '░' * (30 - bar_len)
        print(f"      {intent_type}: {Colors.CYAN}{intent_name}{Colors.END}")
        print(f"      Confidence: |{Colors.GREEN}{bar}{Colors.END}| {conf:.2f}")
        print()
    
    time.sleep(2)
    print_log("INFO", "Final intent: cross_section_limit_plot (confidence: 0.97)", 1)
    
    # =========================================================================
    # STEP 4: Agent Selection
    # =========================================================================
    print_section("STEP 4: Agent Selection & Orchestration")
    
    print_log("INFO", "Evaluating available agents...", 1.5)
    
    agents = [
        ("table_agent", "HEPData CSV parsing, numerical extraction", True),
        ("figure_agent", "Paper figure analysis, legend extraction", True),
        ("text_agent", "Paper text retrieval, context extraction", False),
        ("reasoning_agent", "Physics interpretation, comparison logic", True),
        ("plotter_agent", "Interactive visualization generation", True),
    ]
    
    print(f"\n   {Colors.YELLOW}🤖 Agent Evaluation:{Colors.END}\n")
    
    for agent, desc, selected in agents:
        time.sleep(1.5)
        status = f"{Colors.GREEN}✓ SELECTED{Colors.END}" if selected else f"{Colors.DIM}○ not needed{Colors.END}"
        print(f"      [{status}] {Colors.BOLD}{agent}{Colors.END}")
        print(f"               {Colors.DIM}{desc}{Colors.END}")
        print()
    
    time.sleep(2)
    print_log("INFO", "Selected 4 agents: table_agent, figure_agent, reasoning_agent, plotter_agent", 1)
    print_log("INFO", "Orchestration mode: SEQUENTIAL with PARALLEL_DATA_FETCH", 1)
    
    # =========================================================================
    # STEP 5: Data Retrieval
    # =========================================================================
    print_section("STEP 5: HEPData Retrieval")
    
    print_log("INFO", "Connecting to local HEPData cache...", 1.5)
    print_log("INFO", "Paper: ins2840007 (HSCP Search)", 1)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}📂 Scanning HEPData directory...{Colors.END}")
    print(f"   {Colors.DIM}   Path: data_/article 2/HEPData-ins2840007-v1-csv/{Colors.END}\n")
    time.sleep(2)
    
    # Simulate file discovery
    files = [
        "Figure6left.csv",
        "Figure6right.csv", 
        "AppendixFigure16left.csv",
        "AppendixFigure16right.csv",
        "Table1.csv",
        "Table2.csv",
    ]
    
    print(f"   {Colors.GREEN}✓ Found {len(files)} CSV files{Colors.END}\n")
    time.sleep(1)
    
    for f in files:
        time.sleep(0.5)
        relevance = "🎯 RELEVANT" if "Figure6left" in f or "AppendixFigure16left" in f else "   "
        print(f"      {relevance} {f}")
    
    time.sleep(2)
    print_log("INFO", "Identified 2 relevant files for query", 1)
    
    # =========================================================================
    # STEP 6: Table Agent Execution
    # =========================================================================
    print_section("STEP 6: Table Agent - CSV Parsing")
    
    print_log("INFO", "Activating table_agent...", 1)
    print_log("INFO", "Loading CSV parser module...", 1.5)
    
    # Parse Figure6left.csv
    print(f"\n   {Colors.CYAN}📊 Parsing Figure6left.csv...{Colors.END}")
    time.sleep(1)
    simulate_loading("Reading gluino + stop data", duration=8, steps=30)
    
    print(f"\n   {Colors.GREEN}✓ Extracted data series:{Colors.END}")
    time.sleep(1)
    
    series1 = [
        ("Gluino R-hadron (mass method)", "8 points", "1000-2600 GeV"),
        ("Stop R-hadron (mass method)", "9 points", "400-1400 GeV"),
    ]
    
    for name, points, mass_range in series1:
        time.sleep(1)
        print(f"      • {Colors.BOLD}{name}{Colors.END}")
        print(f"        Points: {points}, Mass range: {mass_range}")
    
    time.sleep(2)
    
    # Parse AppendixFigure16left.csv
    print(f"\n   {Colors.CYAN}📊 Parsing AppendixFigure16left.csv...{Colors.END}")
    time.sleep(1)
    simulate_loading("Reading stau data", duration=6, steps=25)
    
    print(f"\n   {Colors.GREEN}✓ Extracted data series:{Colors.END}")
    time.sleep(1)
    print(f"      • {Colors.BOLD}Stau (ionization method){Colors.END}")
    print(f"        Points: 8 points, Mass range: 200-1029 GeV")
    
    time.sleep(2)
    print_log("INFO", "table_agent completed: 25 total data points extracted", 1)
    
    # =========================================================================
    # STEP 7: Figure Agent Execution
    # =========================================================================
    print_section("STEP 7: Figure Agent - Context Extraction")
    
    print_log("INFO", "Activating figure_agent...", 1)
    print_log("INFO", "Analyzing paper figures for context...", 2)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}🖼️  Mapping CSV data to paper figures...{Colors.END}\n")
    time.sleep(2)
    
    print(f"      Figure6left.csv → {Colors.CYAN}Figure 6 (left panel){Colors.END}")
    print(f"         Title: \"Observed 95% CL upper limits on cross section\"")
    print(f"         Method: Mass reconstruction method")
    time.sleep(2)
    
    print(f"\n      AppendixFigure16left.csv → {Colors.CYAN}Appendix Figure 16 (left panel){Colors.END}")
    print(f"         Title: \"Ionization-only limits\"")
    print(f"         Method: Ionization method (dE/dx only)")
    
    time.sleep(3)
    print_log("INFO", "figure_agent completed: context mapped successfully", 1)
    
    # =========================================================================
    # STEP 8: Reasoning Agent Execution
    # =========================================================================
    print_section("STEP 8: Reasoning Agent - Physics Analysis")
    
    print_log("INFO", "Activating reasoning_agent...", 1)
    print_log("INFO", "Loading physics reasoning module...", 1.5)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}🧠 Analyzing extracted data...{Colors.END}\n")
    
    # Simulate data analysis
    simulate_loading("Computing minimum limits for each model", duration=10, steps=40)
    
    time.sleep(2)
    print(f"\n   {Colors.GREEN}✓ Analysis Results:{Colors.END}\n")
    
    results = [
        ("Gluino R-hadron", "1000 GeV", "3.5 × 10⁻⁴ pb", "0.35 fb"),
        ("Stop R-hadron", "1200 GeV", "2.8 × 10⁻⁴ pb", "0.28 fb"),
        ("Stau", "1029 GeV", "1.1 × 10⁻⁴ pb", "0.11 fb"),
    ]
    
    print(f"      {'Model':<20} {'Mass':<12} {'σ⁹⁵ₒᵦₛ [pb]':<18} {'σ⁹⁵ₒᵦₛ [fb]':<12}")
    print(f"      {'-'*62}")
    
    for model, mass, pb, fb in results:
        time.sleep(1.5)
        print(f"      {model:<20} {mass:<12} {pb:<18} {fb:<12}")
    
    time.sleep(3)
    
    print(f"\n   {Colors.CYAN}💡 Key Finding:{Colors.END}")
    slow_print(f"      The stau (ionization method) achieves the lowest observed limit", 0.02)
    slow_print(f"      at 1.1 × 10⁻⁴ pb (0.11 fb) at mass = 1029 GeV.", 0.02)
    
    time.sleep(2)
    print_log("INFO", "reasoning_agent completed: comparison analysis done", 1)
    
    # =========================================================================
    # STEP 9: Plotter Agent Execution
    # =========================================================================
    print_section("STEP 9: Plotter Agent - Visualization")
    
    print_log("INFO", "Activating plotter_agent...", 1)
    print_log("INFO", "Initializing Plotly backend...", 1.5)
    
    time.sleep(1)
    print(f"\n   {Colors.YELLOW}📈 Generating interactive plot...{Colors.END}\n")
    
    plot_steps = [
        ("Creating figure canvas", 2),
        ("Adding gluino R-hadron trace (8 points)", 3),
        ("Adding stop R-hadron trace (9 points)", 3),
        ("Adding stau trace (8 points)", 3),
        ("Configuring log scale y-axis", 1.5),
        ("Adding axis labels and title", 1.5),
        ("Adding legend", 1),
        ("Applying CMS style formatting", 2),
        ("Generating HTML output", 3),
    ]
    
    for step, duration in plot_steps:
        print(f"      {Colors.DIM}▸{Colors.END} {step}...")
        time.sleep(duration)
        print(f"        {Colors.GREEN}✓ Done{Colors.END}")
    
    time.sleep(2)
    print_log("INFO", "plotter_agent completed: plot saved", 1)
    print(f"\n   {Colors.GREEN}✓ Output: outputs/comprehensive_qa/p1_q1_xsec_limits_updated.html{Colors.END}")
    
    # =========================================================================
    # STEP 10: Response Synthesis
    # =========================================================================
    print_section("STEP 10: Response Synthesis")
    
    print_log("INFO", "Synthesizing agent responses...", 2)
    print_log("INFO", "Merging table_agent + figure_agent + reasoning_agent + plotter_agent outputs", 2)
    
    time.sleep(1)
    simulate_loading("Generating final response", duration=8, steps=30)
    
    time.sleep(2)
    print_log("INFO", "Synthesis complete (confidence: 0.94)", 1)
    
    # =========================================================================
    # STEP 11: Quality Control
    # =========================================================================
    print_section("STEP 11: Control Agent - Quality Validation")
    
    print_log("INFO", "Activating Control Agent...", 1)
    print_log("INFO", "Running quality checks...", 2)
    
    checks = [
        ("Data completeness", "PASS", "All 3 models extracted"),
        ("Unit consistency", "PASS", "All values in pb"),
        ("Plot readability", "PASS", "Log scale, clear legend"),
        ("Physics accuracy", "PASS", "Limits correctly identified"),
        ("Answer completeness", "PASS", "Question fully addressed"),
    ]
    
    print(f"\n   {Colors.YELLOW}✅ Quality Checks:{Colors.END}\n")
    
    for check, status, note in checks:
        time.sleep(1.5)
        status_color = Colors.GREEN if status == "PASS" else Colors.RED
        print(f"      [{status_color}{status}{Colors.END}] {check}")
        print(f"            {Colors.DIM}{note}{Colors.END}")
    
    time.sleep(2)
    print_log("INFO", "Control decision: ACCEPT (quality score: 0.96)", 1)
    
    # =========================================================================
    # FINAL ANSWER
    # =========================================================================
    print_section("FINAL ANSWER")
    
    time.sleep(1)
    
    answer = """
{bold}Goal.{end} Using the {bold}HEPData numerical points{end}, we plot the {bold}observed 95% CL upper limit{end}
on the production cross section, σ⁹⁵ₒᵦₛ, as a function of mass for three benchmark HSCP 
interpretations:

1. {bold}Gluino R-hadron{end} (mass method)
2. {bold}Stop R-hadron{end} (mass method)  
3. {bold}Stau{end} (ionization method)

{bold}Evidence (HEPData CSV files):{end}
• Figure6left.csv → gluino + stop (mass method, observed)
• AppendixFigure16left.csv → stau (ionization method, observed)

{bold}Strongest (Minimum) Observed Limits:{end}

┌─────────────────────┬────────────┬───────────────┬──────────────┬──────────────────┐
│ Model               │ Mass [GeV] │ σ⁹⁵ₒᵦₛ [pb]   │ σ⁹⁵ₒᵦₛ [fb]  │ Method           │
├─────────────────────┼────────────┼───────────────┼──────────────┼──────────────────┤
│ Gluino R-hadron     │ 1000       │ 3.5 × 10⁻⁴    │ 0.35         │ mass method      │
│ Stop R-hadron       │ 1200       │ 2.8 × 10⁻⁴    │ 0.28         │ mass method      │
│ {green}Stau{end}                │ {green}1029{end}       │ {green}1.1 × 10⁻⁴{end}    │ {green}0.11{end}         │ ionization       │
└─────────────────────┴────────────┴───────────────┴──────────────┴──────────────────┘

{bold}Interpretation:{end}
• A {bold}smaller{end} σ⁹⁵ₒᵦₛ means the analysis sets a {bold}more stringent upper bound{end}
• The {green}stau{end} achieves the lowest limit: {green}1.1 × 10⁻⁴ pb = 0.11 fb at 1029 GeV{end}
• {bold}Important caveat:{end} "strongest limit point" ≠ "strongest mass exclusion"
  To claim exclusion: σ⁹⁵ₒᵦₛ < σₜₕₑₒᵣᵧ
""".format(bold=Colors.BOLD, end=Colors.END, green=Colors.GREEN)
    
    print(answer)
    
    time.sleep(2)
    
    # Plot link
    print(f"\n{Colors.CYAN}📊 Plot:{Colors.END}")
    print(f"   file:///Users/ayca.yerlikaya/hep_copilot/outputs/comprehensive_qa/p1_q1_xsec_limits_updated.html")
    
    # =========================================================================
    # Session Summary
    # =========================================================================
    print(f"\n{Colors.BOLD}{Colors.GREEN}")
    print("                           ✅ Analysis Complete                               ")
    print(f"{Colors.END}")
    

    print(f"⏱️  Total agents used: 4")
    print(f"📊 Data points processed: 25")
    print(f"✨ Quality score: 0.96")
    print()

if __name__ == "__main__":
    main()
