"""Best-effort HEPData record matching.

Strategy (hybrid is most practical):
1) Use HEPData search HTML to get candidate record ids.
2) Score candidates vs paper title/arxiv id.
3) Auto-accept if score >= threshold, else return top candidates for user confirmation.

This avoids building per-paper rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple
from urllib.parse import quote
from urllib.request import Request, urlopen

from utils.logger import logger


@dataclass(frozen=True)
class RecordCandidate:
    record_id: str
    title: str
    score: float


def _http_get_text(url: str, timeout: int = 30) -> str:
    req = Request(url, headers={"User-Agent": "hep-copilot/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _similarity(a: str, b: str) -> float:
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a or not b:
        return 0.0

    # Prefer rapidfuzz if available (dynamic import to keep this optional)
    try:
        import importlib

        fuzz_mod = importlib.import_module('rapidfuzz.fuzz')
        token_set_ratio = getattr(fuzz_mod, 'token_set_ratio')
        return float(token_set_ratio(a, b)) / 100.0
    except Exception:
        import difflib

        return difflib.SequenceMatcher(None, a, b).ratio()


def search_candidates(query: str, timeout: int = 30, max_results: int = 10) -> List[Tuple[str, str]]:
    """Return (record_id, title) pairs from HEPData search page."""
    q = quote(query)
    url = f"https://www.hepdata.net/search?q={q}"
    html = _http_get_text(url, timeout=timeout)

    # We try to extract results cards. HEPData HTML can change, so keep this tolerant:
    # - record id appears in /record/ins1234567
    # - title typically near it.
    pattern = re.compile(r"/record/(ins\d+)\"[^>]*>\s*([^<\n]{5,200})\s*<", re.IGNORECASE)

    seen = set()
    out: List[Tuple[str, str]] = []

    for m in pattern.finditer(html):
        rid = m.group(1)
        title = re.sub(r"\s+", " ", m.group(2)).strip()
        key = (rid, title)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
        if len(out) >= max_results:
            break

    # Fallback: if titles failed, at least return record ids
    if not out:
        ids = sorted(set(re.findall(r"/record/(ins\d+)", html, flags=re.IGNORECASE)))
        out = [(rid, "") for rid in ids[:max_results]]

    logger.info(f"HEPData search '{query}': {len(out)} candidates")
    return out


def match_paper_to_hepdata(
    *,
    title: str,
    arxiv_id: Optional[str] = None,
    auto_accept_threshold: float = 0.88,
    timeout: int = 30,
) -> Tuple[Optional[RecordCandidate], List[RecordCandidate]]:
    """Return (accepted, ranked_candidates).

accepted is non-None only if top score >= threshold.
"""
    queries = []
    if arxiv_id:
        queries.append(arxiv_id)
    if title:
        queries.append(title)

    candidates: List[RecordCandidate] = []

    for q in queries:
        for rid, t in search_candidates(q, timeout=timeout):
            score = _similarity(title, t) if t else 0.0
            # If we searched by arxiv_id and got any hit, bump slightly
            if arxiv_id and q == arxiv_id:
                score = max(score, 0.65)
            candidates.append(RecordCandidate(record_id=rid, title=t, score=float(score)))

    # Deduplicate by record_id, keep best title/score
    best_by_id = {}
    for c in candidates:
        prev = best_by_id.get(c.record_id)
        if prev is None or c.score > prev.score:
            best_by_id[c.record_id] = c

    ranked = sorted(best_by_id.values(), key=lambda c: c.score, reverse=True)[:10]
    if not ranked:
        return None, []

    top = ranked[0]
    accepted = top if top.score >= auto_accept_threshold else None
    return accepted, ranked
