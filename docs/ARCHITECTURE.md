# Architecture

HEP-CoPilot is organized as a retrieval-augmented, multi-agent workflow for public high-energy physics search results.

## Core Flow

1. **Ingestion:** arXiv source files and HEPData CSV packages are parsed into structured records.
2. **Storage:** PostgreSQL stores papers, sections, tables, figures, equations, and HEPData bin-level values. pgvector stores semantic embeddings.
3. **Retrieval:** Hybrid retrieval combines vector similarity, keyword/full-text matching, and fuzzy matching.
4. **Routing:** Mission control classifies the query and selects specialist agents.
5. **Agent execution:** The orchestrator runs selected agents and accumulates evidence in graph state.
6. **Plot construction:** Numerical HEPData records are converted into deterministic Plotly figures where appropriate.
7. **Synthesis and control:** The final response is generated from retrieved evidence and checked for unsupported or inconsistent claims.

## Expected Technology Choices

- Embeddings: `allenai-specter`, 768 dimensions.
- Database: PostgreSQL with pgvector.
- LLM backend: Ollama, default model `llama3.2`.
- Retrieval: hybrid vector, full-text, and fuzzy matching.
- Plot reconstruction: structured HEPData-derived numerical records.

## Package Map

```text
database/        Schema, connection management, and initialization.
data_processing/ Publication parsing and HEPData CSV helpers.
retrieval/       Hybrid and multi-paper retrievers.
agents/          Specialist agents.
graph/           Mission control, routing, orchestration, and state.
utils/           Shared embeddings, units, plotting, logging, and guardrails.
scripts/         Command-line ingestion and demo utilities.
```

## Design Principle

The repository prioritizes traceability over automation. A reviewer should be able to identify which public source produced a claim, which numerical record produced a reconstructed plot, and which local service is required for each stage.
