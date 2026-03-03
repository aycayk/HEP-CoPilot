# utils/intent.py
"""
DEPRECATED: This module is superseded by utils/physics_intent.py

The infer_intent function here is kept for backwards compatibility only.
New code should use parse_physics_intent() from utils.physics_intent instead.
"""
from __future__ import annotations

import warnings
from typing import Literal

# Forward import from new module
from utils.physics_intent import parse_physics_intent

IntentType = Literal["limit_1d", "exclusion_2d", "efficiency", "other"]


def infer_intent(question: str) -> IntentType:
    """
    DEPRECATED: Use parse_physics_intent() from utils.physics_intent instead.
    
    This function is kept for backwards compatibility. It now wraps the new
    physics_intent module.
    
    Args:
        question: User question
        
    Returns:
        Legacy intent string: "limit_1d", "exclusion_2d", "efficiency", or "other"
    """
    warnings.warn(
        "infer_intent() is deprecated. Use parse_physics_intent() from "
        "utils.physics_intent for richer intent parsing including theory detection.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Use new parser and return legacy intent
    physics_intent = parse_physics_intent(question)
    return physics_intent.legacy_intent
