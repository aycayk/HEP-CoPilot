"""Service-free orchestration skeleton for the public HEP-CoPilot prototype."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from agents.control_agent import ControlAgent
from agents.equation_agent import EquationAgent
from agents.figure_data_agent import FigureDataAgent
from agents.reasoning_agent import ReasoningAgent
from agents.synthesis_agent import SynthesisAgent
from agents.table_agent import TableAgent
from agents.terminologist_agent import TerminologistAgent
from agents.text_agent import TextAgent
from graph.mission_control import classify_query
from graph.router import route_agents
from graph.state import GraphState


@dataclass
class HEPCoPilot:
    """Small orchestrator that documents the intended agent flow."""

    corpus: Sequence[Mapping[str, Any]] = field(default_factory=list)

    def answer(self, question: str) -> dict[str, Any]:
        """Run deterministic routing and evidence synthesis over local records."""

        classification = classify_query(question)
        selected_agents = route_agents(list(classification["suggested_agents"]))
        state = GraphState(question=question, selected_agents=selected_agents)

        if "text" in selected_agents:
            text_agent = TextAgent()
            state.outputs.append(text_agent.summarize(question, []))
        if "table" in selected_agents:
            table_agent = TableAgent()
            tables = table_agent.retrieve(question, self.corpus)
            state.outputs.append(table_agent.summarize(tables))
        if "figure_data" in selected_agents:
            figure_agent = FigureDataAgent()
            state.outputs.append({"agent": "FigureDataAgent", "records": figure_agent.extract_numeric_records(self.corpus)})
        if "equation" in selected_agents:
            state.outputs.append(EquationAgent().explain({}))
        if "terminologist" in selected_agents:
            state.outputs.append(TerminologistAgent().explain(question))
        if "reasoning" in selected_agents:
            state.outputs.append(ReasoningAgent().compare(self.corpus))

        synthesis = SynthesisAgent().synthesize(question, state.outputs)
        control = ControlAgent(require_sources=False).validate(synthesis, state.outputs)

        return {
            "question": question,
            "selected_agents": selected_agents,
            "answer": synthesis["answer"],
            "sources": synthesis["sources"],
            "control": control,
        }


def ask_copilot(question: str, **_: Any) -> dict[str, Any]:
    """Compatibility entry point used by the Streamlit app."""

    return HEPCoPilot().answer(question)
