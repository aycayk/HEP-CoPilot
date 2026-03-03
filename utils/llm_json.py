"""Utilities for getting structured JSON from an LLM.

This project uses Ollama as the primary LLM backend.
We keep JSON extraction/validation here to avoid scattering fragile parsing logic.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from config.ollama_client import get_ollama_client
from utils.logger import logger


def _strip_code_fences(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    if "```" not in t:
        return t
    parts = t.split("```")
    # Common patterns: ```json ... ``` or ``` ... ```
    if len(parts) >= 3:
        candidate = parts[1]
        candidate = re.sub(r"^\s*json\s*\n", "", candidate, flags=re.IGNORECASE).strip()
        return candidate
    return re.sub(r"```", "", t).strip()


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from arbitrary text."""
    t = _strip_code_fences(text)
    if not t:
        return None

    decoder = json.JSONDecoder()

    # Try to find likely JSON starts
    starts = [m.start() for m in re.finditer(r"\{", t)]
    if not starts and t.startswith("{"):
        starts = [0]

    for start in starts:
        try:
            obj, _ = decoder.raw_decode(t[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Conservative invalid escape fix, then retry
    fixed = re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", t)
    starts = [m.start() for m in re.finditer(r"\{", fixed)]
    for start in starts:
        try:
            obj, _ = decoder.raw_decode(fixed[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    return None


def ollama_generate_json(
    prompt: str,
    model: str = "llama3.2",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    """Ask Ollama for a JSON object and parse it robustly."""
    client = get_ollama_client()
    resp = client.generate(
        model=model,
        prompt=prompt,
        options={"temperature": temperature, "num_predict": max_tokens},
    )

    text = resp.get("response", "") if isinstance(resp, dict) else str(resp)
    obj = extract_first_json_object(text)
    if obj is None:
        logger.warning("LLM did not return valid JSON; returning empty object")
        return {}
    return obj
