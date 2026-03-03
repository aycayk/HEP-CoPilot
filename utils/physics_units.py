"""
Physics Units Utility for HEP-CoPilot
=====================================

Handles comparison and conversion of physical units for high-energy physics.
Critical for cross-paper comparisons (e.g., CMS reports in pb, ATLAS in fb).
"""

from typing import Dict, Optional, Tuple, Union, Any
import re
from utils.logger import logger

# Conversion factors to standard base units
# Cross-sections (base: pb)
XSEC_TO_PB = {
    'pb': 1.0,
    'fb': 0.001,
    'nb': 1000.0,
    'mb': 1.0e6,
    'picobarn': 1.0,
    'femtobarn': 0.001,
    'nanobarn': 1000.0,
}

# Energy/Mass (base: GeV)
ENERGY_TO_GEV = {
    'gev': 1.0,
    'tev': 1000.0,
    'mev': 0.001,
    'kev': 1.0e-6,
}

class PhysicsUnitUtils:
    """Utilities for HEP unit conversion and normalization."""
    
    @staticmethod
    def normalize_value(value: float, unit: str, value_type: str = 'xsec') -> Tuple[float, str]:
        """
        Normalize a value to the base unit for its type.
        
        Args:
            value: The numeric value
            unit: The unit string (e.g., 'fb', 'TeV')
            value_type: 'xsec' (cross-section) or 'energy' (mass/energy)
            
        Returns:
            (normalized_value, base_unit)
            
        Example:
            normalize_value(1000, 'fb', 'xsec') -> (1.0, 'pb')
        """
        if not unit:
            return value, ""
            
        unit_clean = unit.lower().strip()
        
        if value_type == 'xsec':
            if unit_clean in XSEC_TO_PB:
                return value * XSEC_TO_PB[unit_clean], 'pb'
                
        elif value_type == 'energy':
            if unit_clean in ENERGY_TO_GEV:
                return value * ENERGY_TO_GEV[unit_clean], 'GeV'
                
        # If conversion unknown, return original
        logger.warning(f"Unknown unit conversion: {unit} for {value_type}")
        return value, unit

    @staticmethod
    def are_compatible(unit1: str, unit2: str) -> bool:
        """Check if two units measure the same physical quantity."""
        u1 = unit1.lower().strip()
        u2 = unit2.lower().strip()
        
        # Cross-sections
        if u1 in XSEC_TO_PB and u2 in XSEC_TO_PB:
            return True
            
        # Energy/Mass
        if u1 in ENERGY_TO_GEV and u2 in ENERGY_TO_GEV:
            return True
            
        return u1 == u2

    @staticmethod
    def detect_value_type(unit: str) -> str:
        """Guess value type from unit string."""
        u = unit.lower().strip()
        if u in XSEC_TO_PB:
            return 'xsec'
        if u in ENERGY_TO_GEV:
            return 'energy'
        return 'unknown'

    @staticmethod
    def normalize_series(data: list, unit: str, value_type: str) -> Tuple[list, str]:
        """
        Normalize a list of values with explicit value type.
        
        Args:
            data: List of extracted numbers
            unit: The unit string (e.g., 'fb')
            value_type: 'xsec' or 'energy' (MUST be explicit)
            
        Returns:
            (normalized_data, base_unit)
        """
        # Type is now enforced by caller, not guessed
        if not data:
            return [], unit
            
        # Get base unit for this type
        base_unit = PhysicsUnitUtils.normalize_value(0, unit, value_type)[1]
        
        new_data = [PhysicsUnitUtils.normalize_value(v, unit, value_type)[0] for v in data]
        
        return new_data, base_unit
