"""Service-free HEPData CSV parsing smoke tests."""

from __future__ import annotations

from data_processing.hepdata_ingestion import coerce_float, read_hepdata_csv


def test_read_hepdata_csv_ignores_comments(tmp_path) -> None:
    path = tmp_path / "Figure1.csv"
    path.write_text(
        "# HEPData metadata line\n"
        "mass_GeV,observed_pb\n"
        "1000,0.12\n"
        "1200,0.08\n",
        encoding="utf-8",
    )

    rows = read_hepdata_csv(path)

    assert rows == [
        {"mass_GeV": "1000", "observed_pb": "0.12"},
        {"mass_GeV": "1200", "observed_pb": "0.08"},
    ]


def test_coerce_float_handles_missing_and_numeric_values() -> None:
    assert coerce_float("0.12") == 0.12
    assert coerce_float("") is None
    assert coerce_float("not-a-number") is None
