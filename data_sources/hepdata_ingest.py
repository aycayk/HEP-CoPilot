"""HEPData ingestion: normalize HEPData table JSON into hep_figures + hep_bins.

Design:
- Each HEPData table becomes one hep_figures row.
- Each (x, y) point/bin becomes one hep_bins row.
- Keep raw details (units, qualifiers, all errors) in bin_data JSONB.

This enables GraphAgent to answer numeric questions via SQL on hep_bins.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from database.db_manager import DatabaseManager
from utils.embeddings import get_embedding_model
from utils.logger import logger

from data_sources.hepdata_client import HEPDataTableRef, list_tables, download_table_json


def _first(lst: List[Any]) -> Optional[Any]:
    return lst[0] if lst else None


def _parse_x_value(x: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float], Dict[str, Any]]:
    """Parse one independent-variable value item into x_low/x_high/x_mid."""
    # Common keys: low/high, value, errors
    x_low = x.get('low')
    x_high = x.get('high')
    x_mid = x.get('value')

    def _to_float(v):
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    x_low_f = _to_float(x_low)
    x_high_f = _to_float(x_high)
    x_mid_f = _to_float(x_mid)

    if x_mid_f is None and (x_low_f is not None and x_high_f is not None):
        x_mid_f = 0.5 * (x_low_f + x_high_f)

    extra = {k: v for k, v in x.items() if k not in {'low', 'high', 'value'}}
    return x_low_f, x_high_f, x_mid_f, extra


def _parse_y_value(y: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Dict[str, Any]]:
    """Parse one dependent-variable value item into y_value/y_error.

We choose a conservative scalar y_error:
- if there's a symmetric error, use it
- else if there's asym errors, use max(|plus|,|minus|)
- else None
All detailed errors are preserved in bin_data.
"""

    def _to_float(v):
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    y_val = _to_float(y.get('value'))

    errors = y.get('errors') or []
    sym = None
    asym = None

    for e in errors:
        if not isinstance(e, dict):
            continue
        if 'symerror' in e:
            sym = _to_float(e.get('symerror'))
            break

    if sym is None:
        for e in errors:
            if not isinstance(e, dict):
                continue
            if 'asymerror' in e and isinstance(e['asymerror'], dict):
                plus = _to_float(e['asymerror'].get('plus'))
                minus = _to_float(e['asymerror'].get('minus'))
                if plus is not None or minus is not None:
                    p = abs(plus) if plus is not None else 0.0
                    m = abs(minus) if minus is not None else 0.0
                    asym = max(p, m)
                    break

    y_err = sym if sym is not None else asym
    extra = {k: v for k, v in y.items() if k not in {'value'}}
    return y_val, y_err, extra


def _infer_observable(table_json: Dict[str, Any]) -> str:
    # Best-effort: use independent var header if present
    indep = _first(table_json.get('independent_variables') or [])
    if isinstance(indep, dict):
        hdr = indep.get('header') or {}
        name = hdr.get('name')
        units = hdr.get('units')
        if name and units:
            return f"{name} [{units}]"
        if name:
            return str(name)
    return ""


def ingest_hepdata_record(
    *,
    record_id: str,
    paper_id: int,
    version: int = 1,
    max_tables: Optional[int] = None,
    db: Optional[DatabaseManager] = None,
) -> Dict[str, Any]:
    """Ingest all (or first max_tables) tables of a HEPData record into the DB."""

    dbm = db or DatabaseManager()

    embed = None
    if __import__('os').getenv('HEP_COPILOT_DISABLE_EMBEDDINGS', '0') != '1':
        try:
            embed = get_embedding_model()
        except Exception as e:
            logger.warning(f"Embeddings disabled/unavailable; ingesting HEPData without embeddings: {e}")

    tables = list_tables(record_id, version=version)
    if max_tables is not None:
        tables = tables[:max_tables]

    inserted_figures = 0
    inserted_bins = 0
    errors: List[str] = []

    for t in tables:
        try:
            table_json = download_table_json(t)

            caption = table_json.get('title') or t.table_name
            observable = _infer_observable(table_json)

            # HEPData JSON shape:
            # independent_variables: [ {header:{name,units}, values:[{low,high,value}, ...]} ]
            # dependent_variables: [ {header:{name,units}, qualifiers:[...], values:[{value, errors:[...]}]} ]
            indep = _first(table_json.get('independent_variables') or [])
            dep = _first(table_json.get('dependent_variables') or [])

            x_values = (indep or {}).get('values') if isinstance(indep, dict) else None
            y_values = (dep or {}).get('values') if isinstance(dep, dict) else None

            if not isinstance(x_values, list) or not isinstance(y_values, list):
                logger.warning(f"HEPData table '{t.table_name}' missing values; skipping")
                continue

            # Optional figure embedding from caption + observable
            fig_emb = None
            if embed is not None:
                figure_text = f"HEPData table: {caption}\nObservable: {observable}\nRecord: {record_id}"
                fig_emb = embed.embed(figure_text)

            y_header = (dep or {}).get('header') if isinstance(dep, dict) else {}
            y_name = y_header.get('name') if isinstance(y_header, dict) else None
            y_units = y_header.get('units') if isinstance(y_header, dict) else None
            y_vars = [f"{y_name} [{y_units}]" if y_name and y_units else (y_name or "")] if (y_name or y_units) else []

            qualifiers = (dep or {}).get('qualifiers') if isinstance(dep, dict) else []

            figure_id = dbm.insert_figure(
                {
                    'paper_id': paper_id,
                    'figure_number': None,
                    'caption': caption,
                    'label': None,
                    'graphics_path': None,
                    'observable': observable,
                    'y_variables': y_vars,
                    'qualifiers': qualifiers if isinstance(qualifiers, (dict, list)) else {},
                    'metadata': {
                        'source': 'hepdata',
                        'record_id': record_id,
                        'version': version,
                        'table_name': t.table_name,
                        'raw': {'keywords': table_json.get('keywords')},
                    },
                    'embedding': fig_emb,
                }
            )
            inserted_figures += 1

            bins: List[Dict[str, Any]] = []
            n = min(len(x_values), len(y_values))
            for i in range(n):
                x_item = x_values[i]
                y_item = y_values[i]
                if not isinstance(x_item, dict) or not isinstance(y_item, dict):
                    continue

                x_low, x_high, x_mid, x_extra = _parse_x_value(x_item)
                y_val, y_err, y_extra = _parse_y_value(y_item)

                bins.append(
                    {
                        'x_low': x_low,
                        'x_high': x_high,
                        'x_mid': x_mid,
                        'y_value': y_val,
                        'y_error': y_err,
                        'bin_data': {
                            'index': i,
                            'x': x_extra,
                            'y': y_extra,
                            'x_header': (indep or {}).get('header'),
                            'y_header': y_header,
                            'qualifiers': qualifiers,
                        },
                    }
                )

            dbm.bulk_insert_bins(figure_id, bins)
            inserted_bins += len(bins)

        except Exception as e:
            msg = f"HEPData ingest failed for table '{t.table_name}': {e}"
            logger.error(msg)
            errors.append(msg)

    return {
        'record_id': record_id,
        'paper_id': paper_id,
        'version': version,
        'tables_found': len(tables),
        'figures_inserted': inserted_figures,
        'bins_inserted': inserted_bins,
        'errors': errors,
    }
