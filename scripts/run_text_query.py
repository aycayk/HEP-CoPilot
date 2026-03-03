"""CLI: run a DB-backed text-agent query.

Example:
  conda run -n hep_copilot python -m scripts.run_text_query --paper-id 1 \
    --question "What is the integrated luminosity used in this analysis?"
"""

from __future__ import annotations

import argparse
import json

from graph.agent_nodes import text_agent_node


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    p.add_argument("--paper-id", type=int, default=None)
    args = p.parse_args()

    state = {"user_query": {"question": args.question}}
    if args.paper_id is not None:
        state["user_query"]["paper_id"] = args.paper_id

    out = text_agent_node(state)
    resp = out.get("text_agent_response")
    print(json.dumps(resp, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
