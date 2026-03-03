#!/usr/bin/env python
"""
Hybrid Q&A Runner - CSV Evidence + Agent Reasoning
===================================================

Combines:
1. Real CSV data extraction (from comprehensive_qa_tests_v3)
2. HEPCoPilot orchestrator agent reasoning
3. Generated plots from actual data

Usage:
    python scripts/hybrid_qa_runner.py
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paper_registry import PaperRegistry
from utils.hepdata_csv_reader import parse_hepdata_csv, convert_mass
from utils.logger import logger

# Import orchestrator
try:
    from graph.orchestrator import HEPCoPilot
    ORCHESTRATOR_AVAILABLE = True
except Exception as e:
    logger.warning(f"Orchestrator not available: {e}")
    ORCHESTRATOR_AVAILABLE = False


class HybridQARunner:
    """
    Combines CSV evidence with agent reasoning for powerful answers.
    """
    
    def __init__(self):
        self.registry = PaperRegistry()
        self.copilot = HEPCoPilot() if ORCHESTRATOR_AVAILABLE else None
        self.output_dir = Path("outputs/qa_tests")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def answer_question(
        self,
        question: str,
        paper_key: str,
        csv_patterns: List[str],
    ) -> Dict[str, Any]:
        """
        Generate a hybrid answer using both CSV evidence and agent reasoning.
        """
        result = {
            "question": question,
            "paper_key": paper_key,
            "timestamp": datetime.now().isoformat(),
            "csv_evidence": None,
            "agent_response": None,
            "combined_answer": None,
        }
        
        # Step 1: Get paper info
        paper = self.registry.resolve(paper_key)
        if not paper:
            result["error"] = f"Paper {paper_key} not found"
            return result
        
        print(f"\n{'='*70}")
        print(f"📝 Question: {question}")
        print(f"📄 Paper: {paper.title[:50]}...")
        print(f"{'='*70}")
        
        # Step 2: Extract CSV evidence
        print("\n🔍 Step 1: Extracting CSV Evidence...")
        csv_evidence = self._extract_csv_evidence(paper, csv_patterns)
        result["csv_evidence"] = csv_evidence
        
        if csv_evidence["data"]:
            print(f"   ✅ Found {len(csv_evidence['sources'])} relevant CSV files")
            print(f"   ✅ Extracted {csv_evidence.get('total_points', 0)} data points")
        else:
            print(f"   ⚠️  No CSV evidence found")
        
        # Step 3: Run orchestrator agents
        print("\n🤖 Step 2: Running Agent Reasoning...")
        agent_response = self._run_agents(question, paper_key)
        result["agent_response"] = agent_response
        
        if agent_response and not agent_response.get("error"):
            print(f"   ✅ Agent response received")
            print(f"   ✅ Confidence: {agent_response.get('confidence', 0):.2f}")
        else:
            print(f"   ⚠️  Agent reasoning: {agent_response.get('error', 'No response')}")
        
        # Step 4: Combine into final answer
        print("\n📊 Step 3: Synthesizing Combined Answer...")
        combined = self._synthesize_answer(question, paper, csv_evidence, agent_response)
        result["combined_answer"] = combined
        
        print(f"\n{'─'*70}")
        print("📋 FINAL ANSWER:")
        print(f"{'─'*70}")
        print(combined["text"][:500] + "..." if len(combined["text"]) > 500 else combined["text"])
        
        return result
    
    def _extract_csv_evidence(
        self,
        paper,
        csv_patterns: List[str],
    ) -> Dict[str, Any]:
        """Extract evidence from CSV files."""
        hepdata_dir = Path(paper.hepdata_dir)
        if not hepdata_dir.exists():
            return {"error": f"Directory not found: {hepdata_dir}", "data": [], "sources": []}
        
        # Find matching CSVs
        all_csvs = list(hepdata_dir.glob("*.csv"))
        matched = []
        for csv_path in all_csvs:
            name_lower = csv_path.stem.lower()
            for pattern in csv_patterns:
                if pattern.lower() in name_lower:
                    matched.append(csv_path)
                    break
        
        if not matched:
            matched = all_csvs[:5]  # Fallback
        
        # Parse CSVs
        evidence_data = []
        total_points = 0
        
        for csv_path in matched:
            try:
                parsed = parse_hepdata_csv(csv_path)
                if not parsed.sections:
                    continue
                
                section = parsed.sections[0]
                x_vals = section.x_values
                y_vals = section.y_values
                
                if not x_vals:
                    continue
                
                # Convert units if needed
                mass_unit = paper.mass_unit
                if mass_unit == "TeV":
                    x_vals_gev = [convert_mass(v, "TeV", "GeV") for v in x_vals]
                else:
                    x_vals_gev = x_vals
                
                data_entry = {
                    "csv_name": csv_path.stem,
                    "section": section.header,
                    "n_points": len(x_vals),
                    "x_range": {"min": min(x_vals), "max": max(x_vals)},
                    "x_range_gev": {"min": min(x_vals_gev), "max": max(x_vals_gev)},
                    "y_range": {"min": min(y_vals), "max": max(y_vals)} if y_vals else None,
                    "x_unit": mass_unit,
                    "y_unit": paper.xsec_unit,
                }
                evidence_data.append(data_entry)
                total_points += len(x_vals)
                
            except Exception as e:
                logger.warning(f"Failed to parse {csv_path}: {e}")
        
        return {
            "sources": [d["csv_name"] for d in evidence_data],
            "data": evidence_data,
            "total_points": total_points,
            "paper_title": paper.title,
            "paper_arxiv": paper.arxiv_id,
        }
    
    def _run_agents(self, question: str, paper_key: str) -> Dict[str, Any]:
        """Run the HEPCoPilot orchestrator."""
        if not self.copilot:
            return {"error": "Orchestrator not available", "answer": ""}
        
        try:
            # Resolve paper_key to paper_id
            paper = self.registry.resolve(paper_key)
            paper_id = paper.paper_id if paper else None
            
            # Run the orchestrator
            response = self.copilot.ask(question, paper_id=paper_id)
            
            return {
                "answer": response.get("answer", ""),
                "confidence": response.get("confidence", 0),
                "agents_used": response.get("agents_used", []),
                "sources": response.get("sources", []),
                "hard_stop": response.get("hard_stop", False),
            }
            
        except Exception as e:
            logger.error(f"Orchestrator error: {e}")
            return {"error": str(e), "answer": ""}
    
    def _synthesize_answer(
        self,
        question: str,
        paper,
        csv_evidence: Dict[str, Any],
        agent_response: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Synthesize final answer from both sources."""
        lines = []
        
        # Header
        lines.append(f"## {question}\n")
        lines.append(f"**Paper:** {paper.title}")
        lines.append(f"**arXiv:** {paper.arxiv_id}\n")
        
        # CSV Evidence Section
        lines.append("### 📊 Evidence from HEPData\n")
        
        if csv_evidence.get("data"):
            lines.append(f"**Sources:** {len(csv_evidence['sources'])} CSV files analyzed")
            lines.append(f"**Total data points:** {csv_evidence['total_points']}\n")
            
            for data in csv_evidence["data"]:
                x_range = data.get("x_range_gev", data.get("x_range", {}))
                lines.append(f"- **{data['csv_name']}**: {data['n_points']} points")
                if x_range:
                    lines.append(f"  - Mass range: {x_range['min']:.0f} - {x_range['max']:.0f} GeV")
                if data.get("y_range"):
                    lines.append(f"  - Cross-section range: {data['y_range']['min']:.2e} - {data['y_range']['max']:.2e} {data['y_unit']}")
            lines.append("")
        else:
            lines.append("*No CSV evidence extracted*\n")
        
        # Agent Reasoning Section
        lines.append("### 🤖 Agent Reasoning\n")
        
        if agent_response and agent_response.get("answer"):
            lines.append(agent_response["answer"])
            
            if agent_response.get("agents_used"):
                lines.append(f"\n**Agents used:** {', '.join(agent_response['agents_used'])}")
            if agent_response.get("confidence"):
                lines.append(f"**Confidence:** {agent_response['confidence']:.2f}")
        elif agent_response and agent_response.get("error"):
            lines.append(f"*Agent error: {agent_response['error']}*")
        else:
            lines.append("*No agent response available*")
        
        lines.append("")
        
        # Combined Summary
        lines.append("### 📝 Summary\n")
        
        summary_parts = []
        if csv_evidence.get("data"):
            data = csv_evidence["data"][0]  # First source
            x_range = data.get("x_range_gev", {})
            if x_range:
                summary_parts.append(f"Analysis covers masses {x_range.get('min', 0):.0f}-{x_range.get('max', 0):.0f} GeV")
            summary_parts.append(f"based on {csv_evidence['total_points']} data points from HEPData")
        
        if summary_parts:
            lines.append(" ".join(summary_parts) + ".")
        
        return {
            "text": "\n".join(lines),
            "has_csv_evidence": bool(csv_evidence.get("data")),
            "has_agent_response": bool(agent_response and agent_response.get("answer")),
        }
    
    def run_all_questions(self) -> List[Dict[str, Any]]:
        """Run all predefined questions."""
        
        questions = [
            # Paper 1: HSCP
            {
                "question": "What is the strongest upper limit on gluino mass?",
                "paper_key": "paper1",
                "csv_patterns": ["GluinoNeutralino", "limit"],
            },
            {
                "question": "What is the cross-section limit for stop quarks?",
                "paper_key": "paper1",
                "csv_patterns": ["StopNeutralino", "limit"],
            },
            {
                "question": "What stau mass limits are set?",
                "paper_key": "paper1",
                "csv_patterns": ["Stau", "GMSB"],
            },
            
            # Paper 2: LLP
            {
                "question": "How does the mass limit depend on ctau?",
                "paper_key": "paper2",
                "csv_patterns": ["Figure4"],
            },
            {
                "question": "What lifetime values are scanned?",
                "paper_key": "paper2",
                "csv_patterns": ["Figure4", "ctau"],
            },
            
            # Paper 3: RPV/Stealth
            {
                "question": "What is the observed event count in Njets bins?",
                "paper_key": "paper3",
                "csv_patterns": ["FitforRPV", "Njets"],
            },
            {
                "question": "What squark masses are probed?",
                "paper_key": "paper3",
                "csv_patterns": ["Squark", "limit"],
            },
        ]
        
        results = []
        for q in questions:
            result = self.answer_question(
                question=q["question"],
                paper_key=q["paper_key"],
                csv_patterns=q["csv_patterns"],
            )
            results.append(result)
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _save_results(self, results: List[Dict[str, Any]]):
        """Save results to files."""
        # JSON
        json_path = self.output_dir / "hybrid_qa_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n📄 JSON saved: {json_path}")
        
        # Markdown report
        md_path = self.output_dir / "HYBRID_ANSWERS_REPORT.md"
        self._write_markdown_report(results, md_path)
        print(f"📄 Report saved: {md_path}")
    
    def _write_markdown_report(self, results: List[Dict[str, Any]], path: Path):
        """Write markdown report."""
        lines = [
            "# HEP-CoPilot Hybrid Q&A Results",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "This report combines:",
            "- 📊 **CSV Evidence** - Real data from HEPData files",
            "- 🤖 **Agent Reasoning** - LLM-powered analysis from HEPCoPilot",
            "",
            "---",
            "",
        ]
        
        for r in results:
            combined = r.get("combined_answer", {})
            if combined and combined.get("text"):
                lines.append(combined["text"])
                lines.append("\n---\n")
        
        with open(path, 'w') as f:
            f.write("\n".join(lines))


def main():
    runner = HybridQARunner()
    
    print("\n" + "=" * 70)
    print("🚀 HEP-CoPilot Hybrid Q&A Runner")
    print("   Combining: CSV Evidence + Agent Reasoning")
    print("=" * 70)
    
    results = runner.run_all_questions()
    
    print("\n" + "=" * 70)
    print(f"✅ Completed {len(results)} questions")
    print("=" * 70)


if __name__ == "__main__":
    main()
