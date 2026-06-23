# Reproducibility

This repository documents the computational workflow used in the manuscript. Full execution may require local services and external public data downloads, but the code and documentation should allow a reader to understand the pipeline without running every component.

## Python Version

Use Python 3.10 or newer. Python 3.11 is recommended.

## Main Dependencies

Dependencies are listed in `requirements.txt` and grouped by purpose:

- PostgreSQL and pgvector access.
- Local LLM access through Ollama.
- Embeddings with `sentence-transformers`.
- Retrieval and orchestration libraries.
- HEPData and publication parsing utilities.
- Plotly and Matplotlib for visualization.
- Streamlit for local UI demos.
- Pytest and development tooling.

## Local Services

The full workflow expects:

- PostgreSQL with pgvector enabled.
- Ollama serving `llama3.2` for local LLM calls.
- Optional Elasticsearch and Kibana for local logging inspection.

Start the database service with:

```bash
docker compose up -d postgres
python database/init_db.py
```

Start Ollama separately:

```bash
ollama pull llama3.2
ollama serve
```

## Environment Variables

Use `.env.example` as the template. The expected core variables are:

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
GEMINI_API_KEY=
GEMINI_ENABLED=false
DB_HOST=localhost
DB_PORT=5433
DB_NAME=hep_copilot
DB_USER=postgres
DB_PASSWORD=
EMBEDDING_MODEL=allenai-specter
EMBEDDING_DIMENSION=768
```

Real API keys, passwords, and machine-specific paths should remain only in a local `.env` file.

## HEPData CSV Ingestion

HEPData CSV packages are downloaded from the public records listed in `docs/DATA_SOURCES.md`. The repository keeps the manuscript CSV folders under `data/hepdata/`.

Typical local flow:

```bash
python scripts/ingest_hepdata.py --data-root data/hepdata
python scripts/reconstruct_case_study_plots.py --data-root data/hepdata
```

Database-backed ingestion depends on the local PostgreSQL configuration and may require adapting the research prototype for the local environment.

## Embeddings

Embeddings are generated for textual and structured records using `allenai-specter` with 768 dimensions. They are stored in PostgreSQL through pgvector. Embedding generation is deterministic for a fixed model version and input text, but model package versions should be recorded for exact reproduction.

## PostgreSQL And pgvector

PostgreSQL stores canonical paper metadata, parsed text, tables, equations, HEPData figures, and bin-level records. pgvector supports semantic similarity search over embeddings. Full-text and fuzzy retrieval provide complementary lexical matching.

## Reconstructed Plots

Reconstructed plots are generated from structured numerical records derived from HEPData CSV files. These plots are deterministic for fixed input records and plotting code. They should be interpreted as reproductions of public numerical material, not as new experimental results.

## Deterministic And Non-Deterministic Stages

Deterministic stages:

- CSV parsing.
- Unit normalization.
- Database insertion for fixed inputs.
- Hybrid retrieval scoring for fixed indexes.
- Plot reconstruction from structured bin records.

LLM-dependent stages:

- Query classification when routed through a language model.
- Natural-language evidence summaries.
- Final synthesis wording.
- Some reasoning narratives over retrieved evidence.

For manuscript comparisons, deterministic numerical outputs should be preserved separately from LLM-generated prose.
