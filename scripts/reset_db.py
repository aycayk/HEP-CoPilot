"""CLI: reset database content (keep schema).

This is intended for starting fresh during development.
It truncates all data tables and resets identities.

Example:
  conda run -n hep_copilot python -m scripts.reset_db --yes

Safety:
- Requires --yes to run.
"""

from __future__ import annotations

import argparse

from database.db_manager import DatabaseManager


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yes", action="store_true", help="Really delete all rows from DB tables")
    args = p.parse_args()

    if not args.yes:
        raise SystemExit("Refusing to run without --yes")

    db = DatabaseManager()

    # Order doesn't matter with CASCADE, but keep it explicit.
    tables = [
        "hep_bins",
        "hep_figures",
        "table_rows",
        "hep_tables",
        "equations",
        "sections",
        "papers",
    ]

    # TRUNCATE is fast and resets sequences.
    sql = "TRUNCATE " + ", ".join(tables) + " RESTART IDENTITY CASCADE"
    with db.get_cursor() as cur:
        cur.execute(sql)

    print({"status": "ok", "truncated": tables})


if __name__ == "__main__":
    main()
