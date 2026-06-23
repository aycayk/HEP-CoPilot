# HEP-CoPilot

HEP-CoPilot is a research prototype for retrieval-augmented, multi-agent analysis of published high-energy physics searches. It links publication text, HEPData numerical records, and reconstructed plots to support traceable interpretation and cross-paper comparison of searches beyond the Standard Model.

This repository is the public code companion for the manuscript:

**From Experimental Limits to Physical Insight: A Retrieval-Augmented Multi-Agent Framework for Interpreting Searches Beyond the Standard Model**

## Scientific Motivation

Modern collider searches publish results across papers, auxiliary material, HEPData tables, and figures. Comparing these sources across signatures and experiments is useful but labor-intensive. HEP-CoPilot explores how retrieval-augmented language models and deterministic numerical reconstruction can help organize this evidence for particle physicists.

## What The System Does

- Parses publication source material when available, including sections, tables, figures, and equations.
- Ingests HEPData CSV records into PostgreSQL tables.
- Generates embeddings with `allenai-specter` using 768-dimensional vectors.
- Retrieves evidence with hybrid vector, full-text, and fuzzy matching.
- Coordinates specialist agents for text, tables, figures, equations, terminology, reasoning, plotting, synthesis, and source control.
- Reconstructs selected plots from structured HEPData-derived numerical records.
- Supports cross-paper comparison across the reference CMS analyses used in the manuscript.

## What The System Does Not Do

- It does not reinterpret raw collision data.
- It does not replace the statistical procedures of experimental collaborations.
- It does not claim production readiness or full automation of physics interpretation.
- It does not generate new experimental measurements.

## Architecture Overview

The workflow is organized around a multi-agent retrieval pipeline:

1. Publication and HEPData material are parsed and ingested.
2. Textual and structured records are indexed in PostgreSQL with pgvector.
3. Mission control classifies the query and proposes relevant specialist agents.
4. The router and orchestrator execute the selected agents.
5. Specialist agents retrieve textual, tabular, figure-level, equation-level, and terminology evidence.
6. The reasoning agent performs physics-aware comparison over retrieved evidence.
7. The plotter agent reconstructs deterministic Plotly figures from structured numerical records.
8. The synthesis and control agents produce an evidence-grounded response and check source consistency.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/AGENTS.md](docs/AGENTS.md) for more detail.

## Repository Structure

```text
agents/             Specialist agent modules.
config/             Local configuration, settings, and paper manifest.
data/hepdata/       HEPData CSV records for the three manuscript case studies.
data_processing/    Publication parsing and ingestion helpers.
database/           PostgreSQL schema and initialization code.
docs/               Architecture, data source, and reproducibility notes.
graph/              Mission control, routing, orchestration, and graph state.
retrieval/          Hybrid and multi-paper retrieval logic.
scripts/            Ingestion and demo command-line utilities.
tests/              Lightweight service-free smoke tests.
utils/              Shared parsing, units, plotting, logging, and guardrail utilities.
```

## Data Sources

The manuscript uses public HEPData records for three CMS analyses:

- `INS2840007` - CMS HSCP analysis
- `INS2829524` - CMS displaced-jet LLP analysis
- `INS2933169` - CMS top-squark analysis

The repository contains code and reproducibility material. Experimental numerical values should be obtained from HEPData. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Minimal Setup

Use Python 3.10 or newer. Python 3.11 is recommended for the manuscript workflow.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

For full local execution, start PostgreSQL with pgvector:

```bash
docker compose up -d postgres
python database/init_db.py
```

Ollama is the default local LLM backend:

```bash
ollama pull llama3.2
ollama serve
```

Some scripts require local HEPData CSV folders and publication source files. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Scope And Limitations

- The system operates on public publications, arXiv source files when available, and HEPData records.
- The current repository is intended to document the computational workflow used in the manuscript.
- Some components require local services such as PostgreSQL/pgvector and Ollama.
- LLM-generated text can vary across model versions and local inference settings.
- Plot reconstruction is deterministic only when it is driven directly from structured HEPData-derived numerical records.
- The prototype is designed for scientific inspection and reproducibility, not as a deployed public service.

## Lightweight Checks

The service-free checks are intended to validate importability and deterministic helpers without requiring API keys, PostgreSQL, or Ollama:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests
```

Integration tests that require PostgreSQL, Ollama, or full HEPData inputs should be run only after the corresponding local services and data files are configured.

## Release Archive

Create release ZIP files from Git-tracked content rather than by compressing the working directory:

```bash
git archive --format=zip --output hep-copilot-release.zip HEAD
```

This avoids including `.git`, local caches, logs, generated outputs, or machine-specific files.
