"""Run a minimal service-free HEP-CoPilot demo query."""

from __future__ import annotations

import argparse

from graph.orchestrator import HEPCoPilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a deterministic demo query.")
    parser.add_argument(
        "question",
        nargs="?",
        default="Compare the HEPData evidence used for the HSCP and displaced-jet LLP searches.",
    )
    args = parser.parse_args()

    response = HEPCoPilot().answer(args.question)
    print(response["answer"] or "No local evidence corpus was provided for this service-free demo.")
    print(f"Selected agents: {', '.join(response['selected_agents'])}")


if __name__ == "__main__":
    main()
