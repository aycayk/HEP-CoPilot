"""Embedding-generation entry point for local manuscript reproduction.

Full embedding generation requires the configured embedding model
`allenai-specter` and a local PostgreSQL/pgvector database. This script keeps
the public command surface explicit without performing service initialization
at import time.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe local embedding generation settings.")
    parser.add_argument("--model", default="allenai-specter")
    parser.add_argument("--dimension", type=int, default=768)
    args = parser.parse_args()

    print(f"Embedding model: {args.model}")
    print(f"Embedding dimension: {args.dimension}")
    print("Run the project-specific indexing workflow after PostgreSQL/pgvector is configured.")


if __name__ == "__main__":
    main()
