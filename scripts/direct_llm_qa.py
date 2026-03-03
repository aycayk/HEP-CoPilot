#!/usr/bin/env python
"""
Direct LLM Q&A with CSV Evidence
================================

Directly feeds CSV evidence to LLM for reasoning.
No orchestrator overhead - fast and reliable.

Usage:
    python scripts/direct_llm_qa.py
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paper_registry import PaperRegistry
from utils.hepdata_csv_reader import parse_hepdata_csv, convert_mass
from config.ollama_client import chat_response


class DirectLLMQA:
    """Direct LLM Q&A with CSV evidence."""
    
    def __init__(self):
        self.registry = PaperRegistry()
        self.output_dir = Path("outputs/qa_tests")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def answer(
        self,
        question: str,
        paper_key: str,
        csv_patterns: List[str],
    ) -> Dict[str, Any]:
        """Answer using CSV evidence + direct LLM reasoning."""
        
        # Get paper
        paper = self.registry.resolve(paper_key)
        if not paper:
            return {"error": f"Paper {paper_key} not found"}
        
        print(f"\n{'='*70}")
        print(f"📝 {question}")
        print(f"📄 {paper.title[:50]}...")
        print(f"{'='*70}")
        
        # Extract CSV evidence
        print("\n🔍 Extracting CSV Evidence...")
        evidence = self._extract_csv_evidence(paper, csv_patterns)
        
        if not evidence["data"]:
            return {"error": "No CSV evidence found", "evidence": evidence}
        
        print(f"   ✅ {len(evidence['data'])} files, {evidence['total_points']} points")
        
        # Format evidence for LLM
        evidence_text = self._format_evidence(evidence, paper)
        
        # Generate LLM answer
        print("\n🤖 Generating LLM Reasoning...")
        llm_answer = self._generate_llm_answer(question, paper, evidence_text)
        
        print(f"\n{'─'*70}")
        print("📋 ANSWER:")
        print(f"{'─'*70}")
        print(llm_answer[:600] + "..." if len(llm_answer) > 600 else llm_answer)
        
        return {
            "question": question,
            "paper_key": paper_key,
            "paper_title": paper.title,
            "evidence": evidence,
            "answer": llm_answer,
            "timestamp": datetime.now().isoformat(),
        }
    
    def _extract_csv_evidence(self, paper, csv_patterns: List[str]) -> Dict[str, Any]:
        """Extract evidence from CSVs."""
        hepdata_dir = Path(paper.hepdata_dir)
        if not hepdata_dir.exists():
            return {"data": [], "sources": [], "total_points": 0}
        
        # Find CSVs
        all_csvs = list(hepdata_dir.glob("*.csv"))
        matched = []
        for csv_path in all_csvs:
            name_lower = csv_path.stem.lower()
            for pattern in csv_patterns:
                if pattern.lower() in name_lower:
                    matched.append(csv_path)
                    break
        
        if not matched:
            matched = all_csvs[:5]
        
        # Parse
        data = []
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
                
                # Convert units
                if paper.mass_unit == "TeV":
                    x_gev = [convert_mass(v, "TeV", "GeV") for v in x_vals]
                else:
                    x_gev = x_vals
                
                entry = {
                    "csv": csv_path.stem,
                    "section": section.header,
                    "n_points": len(x_vals),
                    "x_raw": {"min": min(x_vals), "max": max(x_vals)},
                    "x_gev": {"min": min(x_gev), "max": max(x_gev)},
                    "y": {"min": min(y_vals), "max": max(y_vals)} if y_vals else None,
                    "x_unit": paper.mass_unit,
                    "y_unit": paper.xsec_unit,
                    # Sample data points
                    "sample_points": [
                        {"x": x_gev[i], "y": y_vals[i] if i < len(y_vals) else None}
                        for i in [0, len(x_vals)//2, -1] if i < len(x_vals)
                    ],
                }
                data.append(entry)
                total_points += len(x_vals)
                
            except Exception as e:
                print(f"   ⚠️  Failed to parse {csv_path.name}: {e}")
        
        return {
            "sources": [d["csv"] for d in data],
            "data": data,
            "total_points": total_points,
        }
    
    def _format_evidence(self, evidence: Dict[str, Any], paper) -> str:
        """Format evidence for LLM prompt."""
        lines = [
            f"PAPER: {paper.title}",
            f"arXiv: {paper.arxiv_id}",
            f"Analysis: {paper.signature_type}",
            "",
            "DATA FROM HEPDATA CSV FILES:",
            "",
        ]
        
        for d in evidence["data"]:
            lines.append(f"📊 {d['csv']}")
            lines.append(f"   Section: {d['section']}")
            lines.append(f"   Data points: {d['n_points']}")
            lines.append(f"   Mass range: {d['x_gev']['min']:.0f} - {d['x_gev']['max']:.0f} GeV")
            if d["y"]:
                lines.append(f"   Cross-section range: {d['y']['min']:.2e} - {d['y']['max']:.2e} {d['y_unit']}")
            
            # Sample points
            if d["sample_points"]:
                lines.append("   Sample points:")
                for pt in d["sample_points"]:
                    if pt["y"] is not None:
                        lines.append(f"      m = {pt['x']:.0f} GeV → σ = {pt['y']:.2e} pb")
            lines.append("")
        
        lines.append(f"TOTAL: {evidence['total_points']} data points from {len(evidence['data'])} files")
        
        return "\n".join(lines)
    
    def _generate_llm_answer(self, question: str, paper, evidence_text: str) -> str:
        """Generate answer using LLM."""
        prompt = f"""You are a particle physics expert analyzing CMS data.

QUESTION: {question}

{evidence_text}

Based ONLY on the evidence above, provide a scientific answer that:
1. Directly addresses the question with specific numbers from the data
2. Explains the physics significance
3. Notes any caveats or limitations

Your answer should be 3-5 paragraphs, well-structured, and cite the CSV sources.
IMPORTANT: Only use numbers that appear in the evidence. Do not make up values."""

        try:
            messages = [{"role": "user", "content": prompt}]
            return chat_response(messages)
        except Exception as e:
            return f"LLM Error: {e}"
    
    def run_all(self):
        """Run all test questions."""
        questions = [
            # Paper 1
            {"q": "What is the strongest upper limit on gluino mass?", "paper": "paper1", "patterns": ["GluinoNeutralino", "limit"]},
            {"q": "What cross-section limits are set for stop quarks?",  "paper": "paper1", "patterns": ["StopNeutralino", "limit"]},
            {"q": "What stau mass limits are set?", "paper": "paper1", "patterns": ["Stau", "GMSB"]},
            
            # Paper 2
            {"q": "How does the mass limit depend on ctau?", "paper": "paper2", "patterns": ["Figure4"]},
            {"q": "What lifetime values are scanned?", "paper": "paper2", "patterns": ["Figure4"]},
            
            # Paper 3
            {"q": "What event counts are observed in Njets bins?", "paper": "paper3", "patterns": ["FitforRPV"]},
            {"q": "What squark masses are probed?", "paper": "paper3", "patterns": ["Squark", "limit"]},
        ]
        
        results = []
        for q in questions:
            result = self.answer(q["q"], q["paper"], q["patterns"])
            results.append(result)
        
        # Save
        self._save_results(results)
        return results
    
    def _save_results(self, results: List[Dict[str, Any]]):
        """Save results."""
        # JSON
        json_path = self.output_dir / "direct_llm_qa_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n📄 JSON: {json_path}")
        
        # Markdown
        md_path = self.output_dir / "DIRECT_LLM_ANSWERS.md"
        lines = [
            "# HEP-CoPilot Direct LLM Q&A Results",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "Each answer combines:",
            "- 📊 Real CSV data from HEPData",
            "- 🤖 LLM reasoning (Llama 3.2)",
            "",
            "---",
            "",
        ]
        
        for r in results:
            if "error" in r:
                lines.append(f"## ❌ {r.get('question', 'Unknown')}\n")
                lines.append(f"Error: {r['error']}\n")
            else:
                lines.append(f"## {r['question']}\n")
                lines.append(f"**Paper:** {r['paper_title']}\n")
                
                # Evidence summary
                ev = r.get("evidence", {})
                if ev.get("data"):
                    lines.append("### Evidence Sources\n")
                    for d in ev["data"]:
                        lines.append(f"- `{d['csv']}`: {d['n_points']} points, {d['x_gev']['min']:.0f}-{d['x_gev']['max']:.0f} GeV")
                    lines.append("")
                
                # Answer
                lines.append("### Answer\n")
                lines.append(r.get("answer", "No answer"))
                lines.append("\n---\n")
        
        with open(md_path, 'w') as f:
            f.write("\n".join(lines))
        print(f"📄 Report: {md_path}")


def main():
    print("\n" + "=" * 70)
    print("🚀 Direct LLM Q&A with CSV Evidence")
    print("=" * 70)
    
    qa = DirectLLMQA()
    results = qa.run_all()
    
    print("\n" + "=" * 70)
    print(f"✅ Completed {len(results)} questions")
    print("=" * 70)


if __name__ == "__main__":
    main()
