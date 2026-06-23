"""Service-free tests for common HEP unit conversions."""

from __future__ import annotations

from utils.physics_units import convert_cross_section, convert_length


def test_cross_section_conversion_to_pb() -> None:
    assert convert_cross_section(1000.0, "fb", "pb") == 1.0
    assert convert_cross_section(2.0, "nb", "pb") == 2000.0


def test_length_conversion_to_mm() -> None:
    assert convert_length(1.0, "cm", "mm") == 10.0
    assert convert_length(1000.0, "um", "mm") == 1.0
