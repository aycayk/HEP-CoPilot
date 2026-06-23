"""High-energy-physics terminology agent."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_TERMS = {
    "hscp": "Heavy stable charged particle; a long-lived charged state that can traverse the detector.",
    "llp": "Long-lived particle; a state with a measurable displacement before decay.",
    "rpv": "R-parity violation; a supersymmetric scenario in which R parity is not conserved.",
    "pgvector": "A PostgreSQL extension for vector similarity search.",
    "hepdata": "A public repository of numerical data associated with high-energy-physics publications.",
}


@dataclass
class TerminologistAgent:
    """Explain HEP terminology in the context of retrieved evidence."""

    glossary: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TERMS))

    def explain(self, term: str, context: str = "") -> dict[str, str]:
        """Return a concise explanation without invoking an external model."""

        key = term.strip().lower()
        definition = self.glossary.get(key, "No curated definition is available in the local glossary.")
        return {
            "agent": "TerminologistAgent",
            "term": term,
            "definition": definition,
            "context": context,
        }
