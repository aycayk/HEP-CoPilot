# Agents

HEP-CoPilot uses specialist agents with narrow responsibilities. The agent names describe their role in the scientific workflow rather than generic chatbot capabilities.

## TextAgent

Retrieves and summarizes publication-level textual evidence, including analysis descriptions, selections, assumptions, and conclusions.

## TableAgent

Handles parsed tables and HEPData-derived table artifacts. It is responsible for locating rows, metrics, units, and numerical values relevant to a query.

## FigureDataAgent

Retrieves figure/data records and HEPData bin-level values. It bridges figure captions, HEPData CSV metadata, and structured numerical bins.

## EquationAgent

Retrieves parsed equations and explains their role in the analysis context.

## TerminologistAgent

Explains high-energy-physics terminology in context, such as HSCP, LLP, RPV, signal regions, and exclusion limits.

## ReasoningAgent

Performs physics-aware comparison and interpretation across retrieved evidence, signatures, experiments, and model assumptions.

## PlotterAgent

Deterministically reconstructs plots from structured numerical records. It should not infer missing experimental values.

## SynthesisAgent

Combines evidence from specialist agents into a final answer with source references.

## ControlAgent

Checks source consistency and prevents unsupported claims, observable mismatches, and paper-confusion errors.
