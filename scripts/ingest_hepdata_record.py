"""CLI helper: ingest a HEPData record into hep_figures/hep_bins.

Example:
  python -m scripts.ingest_hepdata_record --record ins3091053 --paper-id 1 --version 1 --max-tables 5

Requires database configured in config/settings.yaml.
"""

from __future__ import annotations

import argparse

from data_sources.hepdata_ingest import ingest_hepdata_record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--record', required=True, help='HEPData record id, e.g. ins3091053')
    p.add_argument('--paper-id', type=int, required=True, help='papers.paper_id to attach data to')
    p.add_argument('--version', type=int, default=1)
    p.add_argument('--max-tables', type=int, default=None)
    args = p.parse_args()

    result = ingest_hepdata_record(
        record_id=args.record,
        paper_id=args.paper_id,
        version=args.version,
        max_tables=args.max_tables,
    )
    print(result)


if __name__ == '__main__':
    main()
