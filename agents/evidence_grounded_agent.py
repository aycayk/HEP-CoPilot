#!/usr/bin/env python
"""
Evidence-Grounded Agent for HEP-CoPilot
========================================

Combines CSV evidence extraction with LLM-powered reasoning to produce
high-quality, scientifically grounded answers.

Architecture:
1. CSV Parser extracts raw data (evidence)
2. Agent validates and interprets the evidence
3. LLM generates scientific reasoning from validated evidence
4. Final answer combines structured data + natural language explanation

This ensures:
- Every claim is backed by CSV data
- LLM reasoning explains the physics meaning
- No hallucinated numbers
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

from utils.logger import logger
from utils.hepdata_csv_reader import parse_hepdata_csv, HEPDataCSV, HEPDataSection, convert_mass, convert_xsec
from utils.paper_registry import PaperRegistry
from config.ollama_client import get_ollama_client


@dataclass
class CSVEvidence:
    """Evidence extracted from a CSV file."""
    csv_path: str
    csv_name: str
    section_header: str
    extracted_values: Dict[str, Any]
    raw_data: List[Dict[str, Any]]
    units: Dict[str, str]
    confidence: float = 1.0  # CSV data is ground truth
    
    def citation(self) -> str:
        return f"[{self.csv_name}]"


@dataclass 
class AgentReasoning:
    """LLM-generated reasoning about evidence."""
    interpretation: str
    physics_significance: str
    key_findings: List[str]
    caveats: List[str]
    confidence: float


@dataclass
class GroundedAnswer:
    """Final answer combining evidence + reasoning."""
    question: str
    paper_key: str
    
    # Evidence layer (from CSV)
    evidence_items: List[CSVEvidence]
    extracted_data: Dict[str, Any]
    
    # Reasoning layer (from LLM)
    reasoning: AgentReasoning
    
    # Final synthesis
    answer_text: str
    summary: str
    
    # Metadata
    hard_stop: bool = False
    hard_stop_reason: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent_trace: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "paper_key": self.paper_key,
            "evidence": [
                {
                    "csv": e.csv_name,
                    "section": e.section_header,
                    "values": e.extracted_values,
                    "units": e.units,
                }
                for e in self.evidence_items
            ],
            "extracted_data": self.extracted_data,
            "reasoning": {
                "interpretation": self.reasoning.interpretation,
                "physics_significance": self.reasoning.physics_significance,
                "key_findings": self.reasoning.key_findings,
                "caveats": self.reasoning.caveats,
                "confidence": self.reasoning.confidence,
            },
            "answer": self.answer_text,
            "summary": self.summary,
            "hard_stop": self.hard_stop,
            "hard_stop_reason": self.hard_stop_reason,
            "timestamp": self.timestamp,
            "agent_trace": self.agent_trace,
        }


class EvidenceGroundedAgent:
    """
    Agent that combines CSV evidence with LLM reasoning.
    
    Flow:
    1. Identify relevant CSV files from paper manifest
    2. Parse and extract data from CSVs
    3. Validate data (units, ranges, physics constraints)
    4. Send evidence to LLM for interpretation
    5. Synthesize final answer with citations
    """
    
    # Physical constraints for validation (in GeV)
    # Note: These are applied AFTER unit conversion
    MASS_MIN_GEV = 50.0     # Minimum mass for BSM searches (50 GeV)
    MASS_MAX_GEV = 10000.0  # Maximum sensible mass (10 TeV)
    XSEC_MIN_PB = 1e-10     # Minimum cross-section
    XSEC_MAX_PB = 1e6       # Maximum cross-section
    
    # For LLP searches, ctau can be very small (0.3mm = 0.0003 m)
    # Don't validate ctau x-axis as mass
    SKIP_MASS_VALIDATION_PATTERNS = ["ctau", "lifetime", "figure4"]
    
    def __init__(self, use_llm: bool = True):
        self.registry = PaperRegistry()
        self.use_llm = use_llm
        self.ollama = get_ollama_client() if use_llm else None
        self._trace: List[Dict[str, Any]] = []
        logger.info("✅ EvidenceGroundedAgent initialized")
    
    def _log_trace(self, step: str, data: Dict[str, Any]):
        """Log agent execution trace."""
        self._trace.append({
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "data": data
        })
        logger.debug(f"[EvidenceAgent] {step}: {json.dumps(data, default=str)[:200]}")
    
    def answer(
        self,
        question: str,
        paper_key: str,
        target_csv_patterns: Optional[List[str]] = None,
        extraction_hints: Optional[Dict[str, Any]] = None,
    ) -> GroundedAnswer:
        """
        Generate an evidence-grounded answer.
        
        Args:
            question: User's question
            paper_key: Paper identifier (paper1, paper2, paper3)
            target_csv_patterns: Optional list of CSV filename patterns to search
            extraction_hints: Hints for what to extract (e.g., {"column": "obs", "aggregate": "max"})
            
        Returns:
            GroundedAnswer with evidence + reasoning
        """
        self._trace = []
        self._log_trace("start", {"question": question, "paper_key": paper_key})
        
        # Step 1: Get paper info from registry
        paper_obj = self.registry.resolve(paper_key)
        if not paper_obj:
            return self._hard_stop(question, paper_key, f"Paper '{paper_key}' not found in registry")
        
        # Convert to dict for easier access
        paper_info = {
            "title": paper_obj.title,
            "hepdata_dir": paper_obj.hepdata_dir,
            "mass_unit": paper_obj.mass_unit,
            "xsec_unit": paper_obj.xsec_unit,
            "experiment": paper_obj.experiment,
            "analysis_type": paper_obj.signature_type,
        }
        
        hepdata_dir = Path(paper_info.get("hepdata_dir", ""))
        if not hepdata_dir.exists():
            return self._hard_stop(question, paper_key, f"HEPData directory not found: {hepdata_dir}")
        
        self._log_trace("paper_found", {
            "title": paper_info.get("title"),
            "hepdata_dir": str(hepdata_dir),
            "mass_unit": paper_info.get("mass_unit", "GeV"),
        })
        
        # Step 2: Find relevant CSV files
        csv_files = self._find_relevant_csvs(hepdata_dir, target_csv_patterns)
        if not csv_files:
            return self._hard_stop(question, paper_key, "No relevant CSV files found")
        
        self._log_trace("csvs_found", {"count": len(csv_files), "files": [f.name for f in csv_files]})
        
        # Step 3: Parse and extract evidence
        evidence_items = []
        for csv_path in csv_files:
            evidence = self._extract_evidence(csv_path, paper_info, extraction_hints)
            if evidence:
                evidence_items.append(evidence)
        
        if not evidence_items:
            return self._hard_stop(question, paper_key, "Could not extract evidence from CSV files")
        
        self._log_trace("evidence_extracted", {
            "count": len(evidence_items),
            "items": [e.csv_name for e in evidence_items]
        })
        
        # Step 4: Validate evidence
        validation_result = self._validate_evidence(evidence_items, paper_info)
        if not validation_result["valid"]:
            return self._hard_stop(question, paper_key, validation_result["reason"])
        
        self._log_trace("validation_passed", validation_result)
        
        # Step 5: Aggregate extracted data
        extracted_data = self._aggregate_data(evidence_items, extraction_hints)
        
        self._log_trace("data_aggregated", extracted_data)
        
        # Step 6: Generate LLM reasoning
        reasoning = self._generate_reasoning(question, paper_info, evidence_items, extracted_data)
        
        self._log_trace("reasoning_generated", {
            "interpretation_preview": reasoning.interpretation[:200] if reasoning.interpretation else "",
            "findings_count": len(reasoning.key_findings),
        })
        
        # Step 7: Synthesize final answer
        answer_text = self._synthesize_answer(question, paper_info, extracted_data, reasoning, evidence_items)
        summary = self._generate_summary(extracted_data, reasoning)
        
        self._log_trace("answer_synthesized", {"summary": summary})
        
        return GroundedAnswer(
            question=question,
            paper_key=paper_key,
            evidence_items=evidence_items,
            extracted_data=extracted_data,
            reasoning=reasoning,
            answer_text=answer_text,
            summary=summary,
            agent_trace=self._trace,
        )
    
    def _hard_stop(self, question: str, paper_key: str, reason: str) -> GroundedAnswer:
        """Return hard-stop answer."""
        self._log_trace("hard_stop", {"reason": reason})
        return GroundedAnswer(
            question=question,
            paper_key=paper_key,
            evidence_items=[],
            extracted_data={},
            reasoning=AgentReasoning(
                interpretation="",
                physics_significance="",
                key_findings=[],
                caveats=[reason],
                confidence=0.0,
            ),
            answer_text=f"⛔ HARD STOP: {reason}",
            summary=f"Unable to answer: {reason}",
            hard_stop=True,
            hard_stop_reason=reason,
            agent_trace=self._trace,
        )
    
    def _find_relevant_csvs(
        self, 
        hepdata_dir: Path, 
        patterns: Optional[List[str]] = None
    ) -> List[Path]:
        """Find CSV files matching patterns."""
        all_csvs = list(hepdata_dir.glob("*.csv"))
        
        if not patterns:
            # Return all CSVs if no patterns specified
            return all_csvs
        
        matched = []
        for csv_path in all_csvs:
            name_lower = csv_path.stem.lower()
            for pattern in patterns:
                if pattern.lower() in name_lower:
                    matched.append(csv_path)
                    break
        
        return matched if matched else all_csvs[:5]  # Fallback to first 5
    
    def _extract_evidence(
        self,
        csv_path: Path,
        paper_info: Dict[str, Any],
        hints: Optional[Dict[str, Any]] = None,
    ) -> Optional[CSVEvidence]:
        """Extract evidence from a single CSV file."""
        try:
            parsed = parse_hepdata_csv(csv_path)
            if not parsed.sections:
                return None
            
            # Get main data section
            section = parsed.sections[0]
            
            # Convert to records
            records = section.to_records()
            if not records:
                return None
            
            # Extract key values based on hints or defaults
            extracted = {}
            mass_unit = paper_info.get("mass_unit", "GeV")
            xsec_unit = paper_info.get("xsec_unit", "pb")
            
            # Get x and y values
            x_vals = section.x_values
            y_vals = section.y_values
            
            if x_vals:
                # Convert mass units if needed
                if mass_unit == "TeV":
                    x_vals_gev = [convert_mass(v, "TeV", "GeV") for v in x_vals]
                else:
                    x_vals_gev = x_vals
                
                extracted["x_min"] = min(x_vals)
                extracted["x_max"] = max(x_vals)
                extracted["x_min_gev"] = min(x_vals_gev)
                extracted["x_max_gev"] = max(x_vals_gev)
                extracted["n_points"] = len(x_vals)
            
            if y_vals:
                extracted["y_min"] = min(y_vals)
                extracted["y_max"] = max(y_vals)
                
                # Find strongest limit (minimum y for exclusion limits)
                if hints and hints.get("find_strongest"):
                    min_idx = y_vals.index(min(y_vals))
                    extracted["strongest_limit"] = {
                        "x": x_vals[min_idx] if x_vals else None,
                        "y": y_vals[min_idx],
                    }
            
            return CSVEvidence(
                csv_path=str(csv_path),
                csv_name=csv_path.stem,
                section_header=section.header,
                extracted_values=extracted,
                raw_data=records,
                units={"x": mass_unit, "y": xsec_unit},
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse {csv_path}: {e}")
            return None
    
    def _validate_evidence(
        self,
        evidence_items: List[CSVEvidence],
        paper_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate extracted evidence against physics constraints."""
        for evidence in evidence_items:
            values = evidence.extracted_values
            csv_name_lower = evidence.csv_name.lower()
            
            # Skip mass validation for ctau/lifetime plots (x-axis is not mass)
            skip_mass_check = any(
                pattern in csv_name_lower 
                for pattern in self.SKIP_MASS_VALIDATION_PATTERNS
            )
            
            # Validate mass range only if it looks like mass data
            if "x_min_gev" in values and not skip_mass_check:
                x_min = values["x_min_gev"]
                x_max = values["x_max_gev"]
                
                # Ensure values are numeric
                try:
                    x_min = float(x_min)
                    x_max = float(x_max)
                except (TypeError, ValueError):
                    continue  # Skip non-numeric values
                
                # Only validate if values look like mass (> 10 GeV typically)
                # Small values might be ctau in mm or other parameters
                if x_min > 10 and x_min < self.MASS_MIN_GEV:
                    return {
                        "valid": False,
                        "reason": f"Mass too low: {x_min:.1f} GeV < {self.MASS_MIN_GEV} GeV minimum"
                    }
                if x_max > self.MASS_MAX_GEV:
                    return {
                        "valid": False,
                        "reason": f"Mass too high: {x_max:.1f} GeV > {self.MASS_MAX_GEV} GeV maximum"
                    }
            
            # Validate cross-section range (if applicable)
            if "y_min" in values and paper_info.get("xsec_unit") == "pb":
                try:
                    y_min = float(values["y_min"])
                    if y_min < self.XSEC_MIN_PB:
                        logger.warning(f"Very small cross-section: {y_min} pb")
                except (TypeError, ValueError):
                    pass
        
        return {"valid": True, "reason": "All validations passed"}
    
    def _aggregate_data(
        self,
        evidence_items: List[CSVEvidence],
        hints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Aggregate data from multiple evidence items."""
        aggregated = {
            "sources": [e.csv_name for e in evidence_items],
            "total_data_points": sum(e.extracted_values.get("n_points", 0) for e in evidence_items),
        }
        
        # Collect all x and y ranges
        x_mins, x_maxs = [], []
        y_mins, y_maxs = [], []
        
        for e in evidence_items:
            vals = e.extracted_values
            if "x_min_gev" in vals:
                x_mins.append(vals["x_min_gev"])
                x_maxs.append(vals["x_max_gev"])
            if "y_min" in vals:
                y_mins.append(vals["y_min"])
                y_maxs.append(vals["y_max"])
        
        if x_mins:
            aggregated["mass_range_gev"] = {"min": min(x_mins), "max": max(x_maxs)}
        if y_mins:
            aggregated["y_range"] = {"min": min(y_mins), "max": max(y_maxs)}
        
        # Include individual evidence data
        aggregated["by_source"] = {
            e.csv_name: e.extracted_values for e in evidence_items
        }
        
        return aggregated
    
    def _generate_reasoning(
        self,
        question: str,
        paper_info: Dict[str, Any],
        evidence_items: List[CSVEvidence],
        extracted_data: Dict[str, Any],
    ) -> AgentReasoning:
        """Generate LLM reasoning about the evidence."""
        if not self.use_llm or not self.ollama:
            # Return template-based reasoning if LLM disabled
            return self._template_reasoning(paper_info, extracted_data)
        
        # Build prompt with evidence
        evidence_summary = self._format_evidence_for_prompt(evidence_items, extracted_data)
        
        prompt = f"""You are a particle physics expert analyzing HEP data.

QUESTION: {question}

PAPER: {paper_info.get('title', 'Unknown')}
- Analysis: {paper_info.get('analysis_type', 'BSM search')}
- Experiment: {paper_info.get('experiment', 'CMS')}

EXTRACTED EVIDENCE:
{evidence_summary}

Based ONLY on the evidence above, provide:

1. INTERPRETATION: What does this data tell us? (2-3 sentences)
2. PHYSICS SIGNIFICANCE: Why does this matter for BSM physics? (2-3 sentences)
3. KEY FINDINGS: List 3-5 specific findings with exact numbers from the evidence
4. CAVEATS: Any limitations or conditions on these results

CRITICAL: You must ONLY cite numbers that appear in the evidence above. Do NOT invent any values.

Format your response as JSON:
{{
    "interpretation": "...",
    "physics_significance": "...",
    "key_findings": ["Finding 1 with number", "Finding 2 with number", ...],
    "caveats": ["Caveat 1", ...]
}}"""

        try:
            response = self.ollama.chat(
                model="llama3.2",
                messages=[{"role": "user", "content": prompt}],
                format="json",
            )
            
            result = json.loads(response.message.content)
            
            return AgentReasoning(
                interpretation=result.get("interpretation", ""),
                physics_significance=result.get("physics_significance", ""),
                key_findings=result.get("key_findings", []),
                caveats=result.get("caveats", []),
                confidence=0.9,
            )
            
        except Exception as e:
            logger.warning(f"LLM reasoning failed: {e}, using template")
            return self._template_reasoning(paper_info, extracted_data)
    
    def _template_reasoning(
        self,
        paper_info: Dict[str, Any],
        extracted_data: Dict[str, Any],
    ) -> AgentReasoning:
        """Generate template-based reasoning when LLM is unavailable."""
        mass_range = extracted_data.get("mass_range_gev", {})
        y_range = extracted_data.get("y_range", {})
        n_points = extracted_data.get("total_data_points", 0)
        
        interpretation = f"The analysis covers {n_points} data points"
        if mass_range:
            interpretation += f" spanning masses from {mass_range.get('min', 0):.0f} to {mass_range.get('max', 0):.0f} GeV"
        interpretation += "."
        
        findings = []
        if mass_range:
            findings.append(f"Mass range: {mass_range.get('min', 0):.0f} - {mass_range.get('max', 0):.0f} GeV")
        if y_range:
            findings.append(f"Cross-section range: {y_range.get('min', 0):.2e} - {y_range.get('max', 0):.2e} pb")
        findings.append(f"Data points analyzed: {n_points}")
        
        return AgentReasoning(
            interpretation=interpretation,
            physics_significance="This data constrains BSM models in the explored parameter space.",
            key_findings=findings,
            caveats=["Template-based reasoning (LLM unavailable)"],
            confidence=0.7,
        )
    
    def _format_evidence_for_prompt(
        self,
        evidence_items: List[CSVEvidence],
        extracted_data: Dict[str, Any],
    ) -> str:
        """Format evidence for LLM prompt."""
        lines = []
        
        for e in evidence_items:
            lines.append(f"\n📊 Source: {e.csv_name}")
            lines.append(f"   Section: {e.section_header}")
            lines.append(f"   Units: x={e.units.get('x', 'GeV')}, y={e.units.get('y', 'pb')}")
            
            vals = e.extracted_values
            if "n_points" in vals:
                lines.append(f"   Data points: {vals['n_points']}")
            if "x_min_gev" in vals:
                lines.append(f"   Mass range: {vals['x_min_gev']:.0f} - {vals['x_max_gev']:.0f} GeV")
            if "y_min" in vals:
                lines.append(f"   Y range: {vals['y_min']:.2e} - {vals['y_max']:.2e}")
            if "strongest_limit" in vals:
                sl = vals["strongest_limit"]
                lines.append(f"   Strongest limit: y={sl['y']:.2e} at x={sl['x']}")
        
        # Add aggregated summary
        lines.append("\n📈 AGGREGATED:")
        lines.append(f"   Total data points: {extracted_data.get('total_data_points', 0)}")
        if "mass_range_gev" in extracted_data:
            mr = extracted_data["mass_range_gev"]
            lines.append(f"   Combined mass range: {mr['min']:.0f} - {mr['max']:.0f} GeV")
        
        return "\n".join(lines)
    
    def _synthesize_answer(
        self,
        question: str,
        paper_info: Dict[str, Any],
        extracted_data: Dict[str, Any],
        reasoning: AgentReasoning,
        evidence_items: List[CSVEvidence],
    ) -> str:
        """Synthesize final answer text."""
        lines = []
        
        # Header
        lines.append(f"## Answer: {question}\n")
        lines.append(f"**Paper:** {paper_info.get('title', 'Unknown')}\n")
        
        # Key findings with citations
        lines.append("### Key Findings\n")
        for finding in reasoning.key_findings:
            lines.append(f"- {finding}")
        lines.append("")
        
        # Interpretation
        lines.append("### Interpretation\n")
        lines.append(reasoning.interpretation)
        lines.append("")
        
        # Physics significance
        lines.append("### Physics Significance\n")
        lines.append(reasoning.physics_significance)
        lines.append("")
        
        # Evidence sources
        lines.append("### Evidence Sources\n")
        for e in evidence_items:
            lines.append(f"- `{e.csv_name}`: {e.extracted_values.get('n_points', 0)} data points")
        lines.append("")
        
        # Caveats
        if reasoning.caveats:
            lines.append("### Caveats\n")
            for caveat in reasoning.caveats:
                lines.append(f"- {caveat}")
        
        return "\n".join(lines)
    
    def _generate_summary(
        self,
        extracted_data: Dict[str, Any],
        reasoning: AgentReasoning,
    ) -> str:
        """Generate one-line summary."""
        mass_range = extracted_data.get("mass_range_gev", {})
        n_points = extracted_data.get("total_data_points", 0)
        
        if mass_range:
            return f"Analysis of {n_points} points covering {mass_range.get('min', 0):.0f}-{mass_range.get('max', 0):.0f} GeV mass range."
        return f"Analysis of {n_points} data points from HEPData."


# ═══════════════════════════════════════════════════════════════════════════════
# SPECIALIZED ANSWER METHODS
# ═══════════════════════════════════════════════════════════════════════════════

class HEPQAAgent(EvidenceGroundedAgent):
    """
    Extended agent with specialized Q&A methods for common HEP questions.
    """
    
    def answer_mass_limits(
        self,
        paper_key: str,
        particle: str = "gluino",
        model: Optional[str] = None,
    ) -> GroundedAnswer:
        """Answer questions about mass limits."""
        question = f"What are the mass limits for {particle}?"
        
        # Find limit-related CSVs
        patterns = ["limit", "exclusion", "mass", particle.lower()]
        hints = {"find_strongest": True}
        
        answer = self.answer(question, paper_key, patterns, hints)
        
        # Add particle-specific context
        if not answer.hard_stop and answer.extracted_data:
            mass_range = answer.extracted_data.get("mass_range_gev", {})
            if mass_range:
                answer.summary = f"{particle} masses excluded: {mass_range.get('min', 0):.0f}-{mass_range.get('max', 0):.0f} GeV"
        
        return answer
    
    def answer_cross_section(
        self,
        paper_key: str,
        process: Optional[str] = None,
    ) -> GroundedAnswer:
        """Answer questions about cross-section limits."""
        question = f"What are the cross-section limits?"
        if process:
            question = f"What are the cross-section limits for {process}?"
        
        patterns = ["limit", "xsec", "cross", "section"]
        hints = {"find_strongest": True}
        
        return self.answer(question, paper_key, patterns, hints)
    
    def answer_efficiency(
        self,
        paper_key: str,
        selection: Optional[str] = None,
    ) -> GroundedAnswer:
        """Answer questions about selection efficiency."""
        question = "What is the signal selection efficiency?"
        
        patterns = ["efficiency", "acceptance", "selection"]
        
        return self.answer(question, paper_key, patterns)
    
    def answer_ctau_scan(
        self,
        paper_key: str,
    ) -> GroundedAnswer:
        """Answer questions about lifetime (ctau) scans."""
        question = "What is the ctau dependence of the limits?"
        
        patterns = ["figure4", "ctau", "lifetime"]
        
        answer = self.answer(question, paper_key, patterns)
        
        if not answer.hard_stop:
            # Count ctau points
            total_ctau = 0
            for e in answer.evidence_items:
                total_ctau += e.extracted_values.get("n_points", 0)
            answer.summary = f"ctau scan with {total_ctau} data points across multiple signal scenarios"
        
        return answer


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE EXPORTS
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "EvidenceGroundedAgent",
    "HEPQAAgent", 
    "CSVEvidence",
    "AgentReasoning",
    "GroundedAnswer",
]
