"""Common high-energy-physics unit conversions."""

from __future__ import annotations

_CROSS_SECTION_TO_PB = {
    "pb": 1.0,
    "fb": 1.0e-3,
    "ab": 1.0e-6,
    "nb": 1.0e3,
}

_ENERGY_TO_GEV = {
    "gev": 1.0,
    "tev": 1.0e3,
    "mev": 1.0e-3,
}

_LENGTH_TO_MM = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "um": 1.0e-3,
}


def convert_cross_section(value: float, from_unit: str, to_unit: str = "pb") -> float:
    """Convert common cross-section units through picobarns."""

    source = from_unit.strip().lower()
    target = to_unit.strip().lower()
    return value * _CROSS_SECTION_TO_PB[source] / _CROSS_SECTION_TO_PB[target]


def convert_energy(value: float, from_unit: str, to_unit: str = "GeV") -> float:
    """Convert common energy or mass units through GeV."""

    source = from_unit.strip().lower()
    target = to_unit.strip().lower()
    return value * _ENERGY_TO_GEV[source] / _ENERGY_TO_GEV[target]


def convert_length(value: float, from_unit: str, to_unit: str = "mm") -> float:
    """Convert common decay-length units through millimeters."""

    source = from_unit.strip().lower().replace("µm", "um")
    target = to_unit.strip().lower().replace("µm", "um")
    return value * _LENGTH_TO_MM[source] / _LENGTH_TO_MM[target]
