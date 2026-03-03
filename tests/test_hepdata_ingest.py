import types

import data_sources.hepdata_ingest as ingest


class _FakeEmbed:
    def embed(self, text: str):
        # Provide a minimal vector-like object with tolist().
        class _Vec(list):
            def tolist(self):
                return list(self)

        return _Vec([0.0, 0.0, 0.0])


class FakeDB:
    def __init__(self):
        self.figures = []
        self.bins = []
        self._next_figure_id = 100

    def insert_figure(self, fig):
        fig_id = self._next_figure_id
        self._next_figure_id += 1
        self.figures.append((fig_id, fig))
        return fig_id

    def bulk_insert_bins(self, figure_id, bins):
        self.bins.append((figure_id, bins))


def test_ingest_hepdata_record_inserts_expected_bins(monkeypatch):
    # Monkeypatch network-facing funcs
    monkeypatch.setattr(
        ingest,
        "list_tables",
        lambda record_id, version=1: [
            types.SimpleNamespace(table_name="Table 1", table_json_url="http://example/table1")
        ],
    )

    sample_table = {
        "title": "Inclusive cross section",
        "independent_variables": [
            {
                "header": {"name": "pT", "units": "GeV"},
                "values": [
                    {"low": 0, "high": 10},
                    {"low": 10, "high": 20},
                ],
            }
        ],
        "dependent_variables": [
            {
                "header": {"name": "dσ/dpT", "units": "pb/GeV"},
                "qualifiers": [{"name": "sqrt(s)", "value": "13 TeV"}],
                "values": [
                    {"value": 1.0, "errors": [{"symerror": 0.1}]},
                    {"value": 0.5, "errors": [{"asymerror": {"plus": 0.05, "minus": -0.07}}]},
                ],
            }
        ],
        "keywords": ["HEPData"],
    }

    monkeypatch.setattr(ingest, "download_table_json", lambda table_ref: sample_table)
    monkeypatch.setattr(ingest, "get_embedding_model", lambda: _FakeEmbed())

    db = FakeDB()

    result = ingest.ingest_hepdata_record(
        record_id="ins9999999",
        paper_id=1,
        version=1,
        max_tables=None,
        db=db,
    )

    assert result["figures_inserted"] == 1
    assert result["bins_inserted"] == 2
    assert result["errors"] == []

    assert len(db.figures) == 1
    assert len(db.bins) == 1

    figure_id, bins = db.bins[0]
    assert figure_id == db.figures[0][0]
    assert bins[0]["x_mid"] == 5.0
    assert bins[0]["y_value"] == 1.0
    assert bins[0]["y_error"] == 0.1
    assert bins[1]["x_mid"] == 15.0
    assert bins[1]["y_error"] == 0.07
