#!/usr/bin/env python
"""
Comprehensive Q&A Tests V4 - Agent-Based with CSV Evidence
==========================================================

This script combines:
1. Direct CSV parsing for ground-truth evidence
2. LLM-powered reasoning for physics interpretation
3. Full agent tracing for visibility

Every answer includes:
- Raw CSV data (evidence layer)
- Agent reasoning (interpretation layer)
- Execution trace (debugging layer)

Usage:
    python scripts/comprehensive_qa_tests_v4.py              # Run all tests
    python scripts/comprehensive_qa_tests_v4.py --no-llm     # Without LLM (template reasoning)
    python scripts/comprehensive_qa_tests_v4.py --verbose    # Show full traces
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.evidence_grounded_agent import HEPQAAgent, GroundedAnswer, CSVEvidence
from utils.paper_registry import PaperRegistry
from utils.hepdata_csv_reader import parse_hepdata_csv, convert_mass
from utils.logger import logger


# ═══════════════════════════════════════════════════════════════════════════════
# TEST DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TestQuestion:
    """A test question definition."""
    id: str
    paper_key: str
    question: str
    csv_patterns: List[str]
    extraction_hints: Dict[str, Any] = field(default_factory=dict)
    expected_checks: Dict[str, Any] = field(default_factory=dict)
    

TEST_QUESTIONS = [
    # ═══════════════════════════════════════════════════════════════════════════
    # PAPER 1: HSCP (arXiv:2409.10806v2)
    # ═══════════════════════════════════════════════════════════════════════════
    TestQuestion(
        id="P1_Q1",
        paper_key="paper1",
        question="What is the strongest upper limit on the gluino mass in the HSCP analysis?",
        csv_patterns=["GluinoNeutralino", "limit"],
        extraction_hints={"find_strongest": True},
        expected_checks={"mass_min_gev": 100, "mass_max_gev": 5000},
    ),
    TestQuestion(
        id="P1_Q2", 
        paper_key="paper1",
        question="What is the cross-section limit for stops in the HSCP analysis?",
        csv_patterns=["StopNeutralino", "limit"],
        extraction_hints={"find_strongest": True},
        expected_checks={"mass_min_gev": 100, "mass_max_gev": 5000},
    ),
    TestQuestion(
        id="P1_Q3",
        paper_key="paper1",
        question="What is the signal selection efficiency for HSCPs?",
        csv_patterns=["Efficiency"],
        expected_checks={},
    ),
    TestQuestion(
        id="P1_Q4",
        paper_key="paper1",
        question="What stau mass limits are set in the HSCP search?",
        csv_patterns=["Stau", "GMSB"],
        extraction_hints={"find_strongest": True},
        expected_checks={"mass_min_gev": 50},
    ),
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PAPER 2: LLP (arXiv:2410.09164v2)
    # ═══════════════════════════════════════════════════════════════════════════
    TestQuestion(
        id="P2_Q1",
        paper_key="paper2",
        question="How does the excluded mass limit depend on ctau for long-lived particles?",
        csv_patterns=["Figure4a", "Figure4b", "Figure4c"],
        expected_checks={"n_points_min": 10},
    ),
    TestQuestion(
        id="P2_Q2",
        paper_key="paper2",
        question="What lifetime values are scanned in the LLP analysis?",
        csv_patterns=["Figure4"],
        expected_checks={},
    ),
    TestQuestion(
        id="P2_Q3",
        paper_key="paper2",
        question="What is the maximum excluded mass for LLPs?",
        csv_patterns=["Figure4", "limit"],
        extraction_hints={"find_strongest": True},
        expected_checks={},
    ),
    TestQuestion(
        id="P2_Q4",
        paper_key="paper2",
        question="What signal models are considered in the LLP search?",
        csv_patterns=["Figure"],
        expected_checks={},
    ),
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PAPER 3: RPV/Stealth SUSY (arXiv:2506.08825v2)
    # ═══════════════════════════════════════════════════════════════════════════
    TestQuestion(
        id="P3_Q1",
        paper_key="paper3",
        question="What is the observed event count in different Njets bins for RPV SUSY?",
        csv_patterns=["FitforRPV", "Njets"],
        expected_checks={},
    ),
    TestQuestion(
        id="P3_Q2",
        paper_key="paper3",
        question="What gluino mass is excluded in the RPV analysis?",
        csv_patterns=["GluinoMass", "RPV", "limit"],
        extraction_hints={"find_strongest": True},
        expected_checks={},
    ),
    TestQuestion(
        id="P3_Q3",
        paper_key="paper3",
        question="What background estimates are used in the Stealth SUSY search?",
        csv_patterns=["Fit", "background", "Stealth"],
        expected_checks={},
    ),
    TestQuestion(
        id="P3_Q4",
        paper_key="paper3",
        question="What squark masses are probed in the RPV search?",
        csv_patterns=["Squark", "limit"],
        expected_checks={},
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# TEST RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

class AgentTestRunner:
    """Runs tests using the evidence-grounded agent."""
    
    def __init__(self, use_llm: bool = True, verbose: bool = False):
        self.agent = HEPQAAgent(use_llm=use_llm)
        self.verbose = verbose
        self.results: List[Dict[str, Any]] = []
        self.registry = PaperRegistry()
    
    def run_all(self) -> Dict[str, Any]:
        """Run all test questions."""
        print("\n" + "=" * 80)
        print("🧪 HEP-CoPilot Agent-Based Q&A Tests (V4)")
        print(f"   Mode: {'WITH LLM Reasoning' if self.agent.use_llm else 'Template Reasoning Only'}")
        print(f"   Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        passed = 0
        failed = 0
        hard_stops = 0
        
        current_paper = None
        
        for test in TEST_QUESTIONS:
            # Print paper header
            if test.paper_key != current_paper:
                current_paper = test.paper_key
                paper_obj = self.registry.resolve(current_paper)
                paper_title = paper_obj.title if paper_obj else "Unknown"
                print(f"\n{'─' * 80}")
                print(f"📄 {current_paper.upper()}: {paper_title[:60]}...")
                print(f"{'─' * 80}")
            
            result = self.run_test(test)
            self.results.append(result)
            
            # Status
            if result["hard_stop"]:
                hard_stops += 1
                status = "⛔"
            elif result["passed"]:
                passed += 1
                status = "✅"
            else:
                failed += 1
                status = "❌"
            
            print(f"\n{status} [{test.id}] {test.question[:50]}...")
            
            if result["hard_stop"]:
                print(f"   └─ HARD STOP: {result['hard_stop_reason']}")
            else:
                print(f"   └─ Summary: {result['summary']}")
                if self.verbose:
                    self._print_trace(result)
        
        # Summary
        print("\n" + "=" * 80)
        print(f"📊 RESULTS: {passed} passed, {failed} failed, {hard_stops} hard-stops")
        print("=" * 80)
        
        return {
            "total": len(TEST_QUESTIONS),
            "passed": passed,
            "failed": failed,
            "hard_stops": hard_stops,
            "timestamp": datetime.now().isoformat(),
            "results": self.results,
        }
    
    def run_test(self, test: TestQuestion) -> Dict[str, Any]:
        """Run a single test question."""
        try:
            answer = self.agent.answer(
                question=test.question,
                paper_key=test.paper_key,
                target_csv_patterns=test.csv_patterns,
                extraction_hints=test.extraction_hints,
            )
            
            # Validate against expected checks
            validation = self._validate_answer(answer, test.expected_checks)
            
            return {
                "test_id": test.id,
                "question": test.question,
                "paper_key": test.paper_key,
                "passed": validation["passed"],
                "hard_stop": answer.hard_stop,
                "hard_stop_reason": answer.hard_stop_reason,
                "summary": answer.summary,
                "evidence_count": len(answer.evidence_items),
                "evidence_sources": [e.csv_name for e in answer.evidence_items],
                "extracted_data": answer.extracted_data,
                "reasoning": {
                    "interpretation": answer.reasoning.interpretation,
                    "key_findings": answer.reasoning.key_findings,
                    "confidence": answer.reasoning.confidence,
                },
                "full_answer": answer.answer_text,
                "agent_trace": answer.agent_trace,
                "validation": validation,
            }
            
        except Exception as e:
            logger.error(f"Test {test.id} failed with exception: {e}")
            return {
                "test_id": test.id,
                "question": test.question,
                "paper_key": test.paper_key,
                "passed": False,
                "hard_stop": True,
                "hard_stop_reason": f"Exception: {str(e)}",
                "summary": f"Error: {str(e)}",
                "evidence_count": 0,
                "evidence_sources": [],
                "extracted_data": {},
                "reasoning": {},
                "full_answer": "",
                "agent_trace": [],
                "validation": {"passed": False, "issues": [str(e)]},
            }
    
    def _validate_answer(
        self,
        answer: GroundedAnswer,
        expected_checks: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate answer against expected checks."""
        issues = []
        
        if answer.hard_stop:
            return {"passed": False, "issues": [answer.hard_stop_reason]}
        
        data = answer.extracted_data
        
        # Check mass range
        if "mass_min_gev" in expected_checks:
            mass_range = data.get("mass_range_gev", {})
            if mass_range:
                if mass_range.get("min", 0) < expected_checks["mass_min_gev"]:
                    issues.append(f"Mass min too low: {mass_range.get('min')}")
        
        if "mass_max_gev" in expected_checks:
            mass_range = data.get("mass_range_gev", {})
            if mass_range:
                if mass_range.get("max", 0) > expected_checks["mass_max_gev"]:
                    issues.append(f"Mass max too high: {mass_range.get('max')}")
        
        # Check data point count
        if "n_points_min" in expected_checks:
            n_points = data.get("total_data_points", 0)
            if n_points < expected_checks["n_points_min"]:
                issues.append(f"Too few data points: {n_points} < {expected_checks['n_points_min']}")
        
        return {
            "passed": len(issues) == 0,
            "issues": issues,
        }
    
    def _print_trace(self, result: Dict[str, Any]):
        """Print agent execution trace."""
        trace = result.get("agent_trace", [])
        if not trace:
            return
        
        print("   ┌─ AGENT TRACE:")
        for step in trace:
            step_name = step.get("step", "unknown")
            step_data = step.get("data", {})
            
            # Format step data compactly
            if step_name == "csvs_found":
                files = step_data.get("files", [])
                print(f"   │  📂 Found {len(files)} CSVs: {', '.join(files[:3])}...")
            elif step_name == "evidence_extracted":
                count = step_data.get("count", 0)
                print(f"   │  📊 Extracted evidence from {count} files")
            elif step_name == "reasoning_generated":
                findings = step_data.get("findings_count", 0)
                print(f"   │  🧠 Generated {findings} key findings")
            elif step_name == "hard_stop":
                reason = step_data.get("reason", "unknown")
                print(f"   │  ⛔ Hard stop: {reason}")
        print("   └─")
    
    def save_results(self, output_dir: Path):
        """Save results to files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save JSON results
        json_path = output_dir / "qa_results_v4.json"
        with open(json_path, 'w') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "mode": "llm" if self.agent.use_llm else "template",
                "results": self.results,
            }, f, indent=2, default=str)
        print(f"\n📄 JSON results saved to: {json_path}")
        
        # Save Markdown report
        md_path = output_dir / "ANSWERS_REPORT_V4.md"
        self._write_markdown_report(md_path)
        print(f"📄 Markdown report saved to: {md_path}")
    
    def _write_markdown_report(self, path: Path):
        """Write detailed markdown report."""
        lines = [
            "# HEP-CoPilot Q&A Results (V4 - Agent-Based)",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Mode:** {'With LLM Reasoning' if self.agent.use_llm else 'Template Reasoning'}",
            "",
            "---",
            "",
        ]
        
        # Summary table
        lines.extend([
            "## Summary",
            "",
            "| Test ID | Paper | Status | Evidence Files |",
            "|---------|-------|--------|----------------|",
        ])
        
        for r in self.results:
            status = "⛔ HARD STOP" if r["hard_stop"] else ("✅ PASS" if r["passed"] else "❌ FAIL")
            sources = ", ".join(r.get("evidence_sources", [])[:2])
            lines.append(f"| {r['test_id']} | {r['paper_key']} | {status} | {sources} |")
        
        lines.extend(["", "---", ""])
        
        # Detailed results
        current_paper = None
        for r in self.results:
            if r["paper_key"] != current_paper:
                current_paper = r["paper_key"]
                paper_obj = self.registry.resolve(current_paper)
                paper_title = paper_obj.title if paper_obj else "Unknown"
                lines.extend([
                    f"## {current_paper.upper()}: {paper_title}",
                    "",
                ])
            
            # Question header
            status_emoji = "⛔" if r["hard_stop"] else ("✅" if r["passed"] else "❌")
            lines.extend([
                f"### {status_emoji} {r['test_id']}: {r['question']}",
                "",
            ])
            
            if r["hard_stop"]:
                lines.extend([
                    f"**HARD STOP:** {r['hard_stop_reason']}",
                    "",
                ])
                continue
            
            # Evidence
            lines.extend([
                "**Evidence Sources:**",
                "",
            ])
            for src in r.get("evidence_sources", []):
                lines.append(f"- `{src}`")
            lines.append("")
            
            # Extracted data
            if r.get("extracted_data"):
                lines.extend([
                    "**Extracted Data:**",
                    "",
                    "```json",
                    json.dumps(r["extracted_data"], indent=2, default=str),
                    "```",
                    "",
                ])
            
            # Reasoning
            reasoning = r.get("reasoning", {})
            if reasoning.get("interpretation"):
                lines.extend([
                    "**Interpretation:**",
                    "",
                    reasoning["interpretation"],
                    "",
                ])
            
            if reasoning.get("key_findings"):
                lines.extend([
                    "**Key Findings:**",
                    "",
                ])
                for finding in reasoning["key_findings"]:
                    lines.append(f"- {finding}")
                lines.append("")
            
            lines.extend(["---", ""])
        
        # Agent trace section
        lines.extend([
            "## Agent Execution Traces",
            "",
            "Each answer was generated through the following agent pipeline:",
            "",
            "```",
            "CSV Files → Parse → Extract Evidence → Validate → LLM Reasoning → Synthesize Answer",
            "```",
            "",
        ])
        
        with open(path, 'w') as f:
            f.write("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run agent-based Q&A tests")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM reasoning")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show full traces")
    parser.add_argument("--output", "-o", default="outputs/qa_tests", help="Output directory")
    
    args = parser.parse_args()
    
    runner = AgentTestRunner(
        use_llm=not args.no_llm,
        verbose=args.verbose,
    )
    
    results = runner.run_all()
    
    # Save results
    output_dir = Path(args.output)
    runner.save_results(output_dir)
    
    # Return exit code
    sys.exit(0 if results["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
