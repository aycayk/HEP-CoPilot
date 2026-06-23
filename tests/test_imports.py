"""Service-free import checks for public architecture modules."""

from __future__ import annotations

import importlib


def test_public_agent_modules_import() -> None:
    modules = [
        "agents.text_agent",
        "agents.table_agent",
        "agents.figure_data_agent",
        "agents.equation_agent",
        "agents.terminologist_agent",
        "agents.reasoning_agent",
        "agents.plotter_agent",
        "agents.synthesis_agent",
        "agents.control_agent",
    ]

    for module_name in modules:
        importlib.import_module(module_name)


def test_public_pipeline_modules_import() -> None:
    modules = [
        "data_processing.hepdata_ingestion",
        "data_processing.latex_parser",
        "config",
        "utils.observable_guard",
        "database.db_manager",
        "graph.state",
        "graph.mission_control",
        "graph.router",
        "graph.orchestrator",
        "retrieval.hybrid_retriever",
        "retrieval.multi_paper_retriever",
        "utils.plot_factory",
        "utils.physics_units",
    ]

    for module_name in modules:
        importlib.import_module(module_name)
