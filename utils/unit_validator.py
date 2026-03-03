"""
Unit Validator - Ensures consistent units across the application.

Prevents common errors like:
- Displaying 1400 GeV as "1400 TeV"
- Mixing pb and fb without conversion
- Unrealistic mass/cross-section values
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class UnitType(Enum):
    MASS = "mass"
    CROSS_SECTION = "cross_section"
    LIFETIME = "lifetime"
    UNKNOWN = "unknown"


@dataclass
class UnitValidationResult:
    """Result of a unit validation check."""
    is_valid: bool
    original_value: float
    original_unit: str
    corrected_value: Optional[float] = None
    corrected_unit: Optional[str] = None
    warning: Optional[str] = None
    reason_code: Optional[str] = None
    
    @property
    def display_value(self) -> str:
        """Get the best value to display."""
        if self.corrected_value is not None:
            return f"{self.corrected_value:.4g} {self.corrected_unit}"
        return f"{self.original_value:.4g} {self.original_unit}"
    
    @property
    def dual_display(self) -> str:
        """Get both original and corrected for transparency."""
        if self.corrected_value is not None:
            return (f"{self.corrected_value:.4g} {self.corrected_unit} "
                   f"(= {self.original_value:.4g} {self.original_unit})")
        return f"{self.original_value:.4g} {self.original_unit}"


class UnitValidator:
    """
    Validates and corrects unit inconsistencies.
    
    Usage:
        validator = UnitValidator()
        result = validator.validate_mass(1400, "GeV")
        if not result.is_valid:
            print(f"Warning: {result.warning}")
        print(result.display_value)
    """
    
    # Thresholds for anomaly detection
    MAX_REALISTIC_MASS_GEV = 10000  # 10 TeV
    MAX_REALISTIC_MASS_TEV = 10
    MIN_REALISTIC_XSEC_PB = 1e-12
    MAX_REALISTIC_XSEC_PB = 1000
    
    # Conversion factors
    CONVERSIONS = {
        ('GeV', 'TeV'): 0.001,
        ('TeV', 'GeV'): 1000,
        ('pb', 'fb'): 1000,
        ('fb', 'pb'): 0.001,
        ('mm', 'm'): 0.001,
        ('m', 'mm'): 1000,
        ('mm', 'cm'): 0.1,
        ('cm', 'mm'): 10,
    }
    
    def __init__(self):
        self.validation_log: List[UnitValidationResult] = []
    
    def convert(self, value: float, from_unit: str, to_unit: str) -> Optional[float]:
        """Convert a value between units."""
        if from_unit == to_unit:
            return value
        
        key = (from_unit, to_unit)
        if key in self.CONVERSIONS:
            return value * self.CONVERSIONS[key]
        
        # Try inverse
        inverse_key = (to_unit, from_unit)
        if inverse_key in self.CONVERSIONS:
            return value / self.CONVERSIONS[inverse_key]
        
        logger.warning(f"No conversion available: {from_unit} -> {to_unit}")
        return None
    
    def validate_mass(self, value: float, unit: str, 
                      expected_unit: Optional[str] = None) -> UnitValidationResult:
        """
        Validate a mass value.
        
        Checks for:
        - Unrealistically large values (e.g., 1400 in TeV is suspicious)
        - Unit mismatches
        """
        result = UnitValidationResult(
            is_valid=True,
            original_value=value,
            original_unit=unit
        )
        
        # Normalize unit
        unit_lower = unit.lower().strip()
        
        # Check for suspicious values
        if unit_lower == 'tev':
            if value > self.MAX_REALISTIC_MASS_TEV:
                # Likely meant GeV
                result.is_valid = False
                result.warning = f"Mass {value} TeV seems unrealistic. Did you mean {value} GeV = {value/1000:.3f} TeV?"
                result.reason_code = "MASS_UNIT_ANOMALY"
                result.corrected_value = value / 1000
                result.corrected_unit = "TeV"
                logger.warning(result.warning)
            else:
                result.corrected_value = value
                result.corrected_unit = "TeV"
                
        elif unit_lower == 'gev':
            if value > self.MAX_REALISTIC_MASS_GEV:
                result.is_valid = False
                result.warning = f"Mass {value} GeV exceeds realistic threshold ({self.MAX_REALISTIC_MASS_GEV} GeV)"
                result.reason_code = "MASS_TOO_LARGE"
            else:
                result.corrected_value = value
                result.corrected_unit = "GeV"
        else:
            result.warning = f"Unknown mass unit: {unit}"
            result.reason_code = "UNKNOWN_UNIT"
        
        # Convert to expected unit if specified
        if expected_unit and result.corrected_value is not None:
            if result.corrected_unit != expected_unit:
                converted = self.convert(result.corrected_value, result.corrected_unit, expected_unit)
                if converted is not None:
                    result.corrected_value = converted
                    result.corrected_unit = expected_unit
        
        self.validation_log.append(result)
        return result
    
    def validate_cross_section(self, value: float, unit: str,
                               expected_unit: Optional[str] = None) -> UnitValidationResult:
        """
        Validate a cross-section value.
        
        Checks for:
        - Unrealistic values
        - pb/fb confusion
        """
        result = UnitValidationResult(
            is_valid=True,
            original_value=value,
            original_unit=unit
        )
        
        unit_lower = unit.lower().strip()
        
        # Convert to pb for validation
        value_pb = value
        if unit_lower == 'fb':
            value_pb = value * 0.001
        elif unit_lower != 'pb':
            result.warning = f"Unknown cross-section unit: {unit}"
            result.reason_code = "UNKNOWN_UNIT"
            self.validation_log.append(result)
            return result
        
        # Check realistic range
        if value_pb < self.MIN_REALISTIC_XSEC_PB:
            result.warning = f"Cross-section {value} {unit} is extremely small"
            result.reason_code = "XSEC_TOO_SMALL"
        elif value_pb > self.MAX_REALISTIC_XSEC_PB:
            result.is_valid = False
            result.warning = f"Cross-section {value} {unit} exceeds realistic range"
            result.reason_code = "XSEC_TOO_LARGE"
        
        result.corrected_value = value
        result.corrected_unit = unit
        
        # Convert to expected unit if specified
        if expected_unit and result.corrected_value is not None:
            converted = self.convert(value, unit, expected_unit)
            if converted is not None:
                result.corrected_value = converted
                result.corrected_unit = expected_unit
        
        self.validation_log.append(result)
        return result
    
    def validate_lifetime(self, value: float, unit: str) -> UnitValidationResult:
        """Validate a lifetime (cτ) value."""
        result = UnitValidationResult(
            is_valid=True,
            original_value=value,
            original_unit=unit
        )
        
        # Basic validation
        if value < 0:
            result.is_valid = False
            result.warning = "Lifetime cannot be negative"
            result.reason_code = "NEGATIVE_LIFETIME"
        
        result.corrected_value = value
        result.corrected_unit = unit
        
        self.validation_log.append(result)
        return result
    
    def format_mass_consistent(self, value: float, input_unit: str, 
                               prefer_unit: str = "GeV") -> str:
        """
        Format a mass value consistently.
        
        Returns string like "1.4 TeV (= 1400 GeV)" for clarity.
        """
        result = self.validate_mass(value, input_unit, expected_unit=prefer_unit)
        
        if prefer_unit.lower() == 'tev' and result.corrected_unit == 'TeV':
            gev_val = result.corrected_value * 1000
            return f"{result.corrected_value:.2f} TeV (= {gev_val:.0f} GeV)"
        elif prefer_unit.lower() == 'gev' and result.corrected_unit == 'GeV':
            tev_val = result.corrected_value / 1000
            return f"{result.corrected_value:.0f} GeV (= {tev_val:.3f} TeV)"
        
        return result.display_value
    
    def format_xsec_consistent(self, value: float, input_unit: str,
                               prefer_unit: str = "pb") -> str:
        """
        Format a cross-section value consistently.
        
        Returns string like "0.621 fb (= 0.000621 pb)" for clarity.
        """
        result = self.validate_cross_section(value, input_unit, expected_unit=prefer_unit)
        
        if result.corrected_value is None:
            return f"{value} {input_unit}"
        
        # Show dual representation
        if prefer_unit.lower() == 'pb':
            fb_val = result.corrected_value * 1000
            return f"{result.corrected_value:.6f} pb (= {fb_val:.3f} fb)"
        elif prefer_unit.lower() == 'fb':
            pb_val = result.corrected_value * 0.001
            return f"{result.corrected_value:.3f} fb (= {pb_val:.6f} pb)"
        
        return result.display_value
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """Get summary of all validations performed."""
        total = len(self.validation_log)
        valid = sum(1 for r in self.validation_log if r.is_valid)
        warnings = [r.warning for r in self.validation_log if r.warning]
        reason_codes = [r.reason_code for r in self.validation_log if r.reason_code]
        
        return {
            'total_checks': total,
            'valid': valid,
            'invalid': total - valid,
            'warnings': warnings,
            'reason_codes': list(set(reason_codes)),
            'pass_rate': valid / total if total > 0 else 1.0
        }
    
    def clear_log(self):
        """Clear the validation log."""
        self.validation_log = []


# Singleton instance
_validator_instance = None


def get_unit_validator() -> UnitValidator:
    """Get the global unit validator instance."""
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = UnitValidator()
    return _validator_instance


def reset_unit_validator():
    """Reset the validator (useful for per-query fresh state)."""
    global _validator_instance
    _validator_instance = UnitValidator()
    return _validator_instance


# Convenience functions
def validate_mass(value: float, unit: str, expected_unit: str = None) -> UnitValidationResult:
    """Validate a mass value."""
    return get_unit_validator().validate_mass(value, unit, expected_unit)


def validate_xsec(value: float, unit: str, expected_unit: str = None) -> UnitValidationResult:
    """Validate a cross-section value."""
    return get_unit_validator().validate_cross_section(value, unit, expected_unit)


def format_mass(value: float, unit: str, prefer: str = "GeV") -> str:
    """Format mass consistently."""
    return get_unit_validator().format_mass_consistent(value, unit, prefer)


def format_xsec(value: float, unit: str, prefer: str = "pb") -> str:
    """Format cross-section consistently."""
    return get_unit_validator().format_xsec_consistent(value, unit, prefer)
