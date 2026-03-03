# utils/figure_tagger.py
from __future__ import annotations

import re
from typing import List, Set


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def extract_keywords(question: str) -> Set[str]:
    q = normalize_text(question)

    keys = set()

    # physics-y triggers
    if any(k in q for k in ["displaced", "vertex", "dv", "displaced jet", "llp", "long-lived", "ctau", "cτ", "lifetime"]):
        keys |= {"llp", "displaced", "ctau"}

    if any(k in q for k in ["ionization", "d edx", "dE/dx".lower(), "dedx", "dédx", "hscp", "heavy charged"]):
        keys |= {"hscp", "dedx", "ionization"}

    if any(k in q for k in ["stop", "squark", "rpv", "susy", "stealth"]):
        keys |= {"susy", "stop"}

    if any(k in q for k in ["95% cl", "upper limit", "limit", "excluded", "exclusion"]):
        keys |= {"limit95"}

    if any(k in q for k in ["theory", "sigma", "cross section", "kesit", "çapraz kesit"]):
        keys |= {"theory", "xsec"}

    return keys


def tag_figure(caption: str, observable: str, columns: List[str], metadata_name: str = "") -> List[str]:
    text = normalize_text(" ".join([caption or "", observable or "", metadata_name or "", " ".join(columns or [])]))

    tags = set()

    # generic
    if "95% cl" in text or "upper limit" in text or "limit" in text:
        tags.add("limit95")

    # LLP/displaced
    if any(k in text for k in ["displaced", "long-lived", "llp", "cτ", "ctau", "lifetime"]):
        tags |= {"llp", "displaced", "ctau"}

    # HSCP / dE/dx
    if any(k in text for k in ["ionization", "dE/dx".lower(), "dedx", "hscp"]):
        tags |= {"hscp", "dedx"}

    # SUSY/stop
    if any(k in text for k in ["susy", "rpv", "squark", "stop", r"\tilde{t}".lower()]):
        tags |= {"susy", "stop"}

    # Column-driven hints
    cols = " ".join([c.lower() for c in (columns or [])])
    if any(k in cols for k in ["observed", "expected", "1 s.d.", "2 s.d."]):
        tags.add("limit_band")

    if any(k in cols for k in ["theory", "cross section [pb]", "cross section [fb]"]):
        tags.add("theory")

    return sorted(tags)
