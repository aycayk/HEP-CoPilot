"""HEPData client (stdlib-only).

Goals:
- Avoid per-paper custom parsing.
- Work with HEPData's stable download endpoints.

This client intentionally uses urllib so we don't add new third-party deps.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from urllib.request import Request, urlopen

from utils.logger import logger


@dataclass(frozen=True)
class HEPDataTableRef:
    record_id: str
    table_name: str  # human-readable name
    version: int = 1

    def json_url(self) -> str:
        # HEPData expects URL-encoded table name
        return f"https://www.hepdata.net/download/table/{self.record_id}/{quote(self.table_name, safe='')}/{self.version}/json"


def _http_get_text(url: str, timeout: int = 30) -> str:
    req = Request(url, headers={"User-Agent": "hep-copilot/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_get_json(url: str, timeout: int = 30) -> Dict[str, Any]:
    txt = _http_get_text(url, timeout=timeout)
    return json.loads(txt)


def list_tables(record_id: str, version: int = 1, timeout: int = 30) -> List[HEPDataTableRef]:
    """Scrape the record page for table names.

HEPData exposes direct JSON download links on the record page.
We avoid depending on an undocumented JSON search API.

Returns table refs with human-readable names.
"""
    url = f"https://www.hepdata.net/record/{record_id}?version={version}"
    html = _http_get_text(url, timeout=timeout)

    # Extract occurrences like: /download/table/ins3091053/<TABLE_NAME>/<VERSION>/json
    pattern = re.compile(r"/download/table/(ins\d+)/([^/]+)/(?P<ver>\d+)/json")

    refs: List[HEPDataTableRef] = []
    seen: set[Tuple[str, int]] = set()

    for m in pattern.finditer(html):
        rec = m.group(1)
        if rec != record_id:
            continue
        ver = int(m.group("ver"))
        if ver != version:
            continue
        encoded_name = m.group(2)
        # decode best-effort (table names are URL-encoded; urllib.parse.unquote would be ideal,
        # but we keep it simple and let user-facing be slightly encoded if needed).
        # We'll re-quote when downloading anyway.
        try:
            from urllib.parse import unquote

            name = unquote(encoded_name)
        except Exception:
            name = encoded_name

        key = (name, ver)
        if key in seen:
            continue
        seen.add(key)
        refs.append(HEPDataTableRef(record_id=record_id, table_name=name, version=ver))

    logger.info(f"HEPData: found {len(refs)} tables for {record_id} v{version}")
    return refs


def download_table_json(table: HEPDataTableRef, timeout: int = 30) -> Dict[str, Any]:
    """Download a single HEPData table as JSON."""
    url = table.json_url()
    data = _http_get_json(url, timeout=timeout)
    return data
