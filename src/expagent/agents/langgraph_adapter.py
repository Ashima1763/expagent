"""An optional LangGraph view of the orchestrator (``pip install "expagent[langgraph]"``).

The core orchestrator is a small state machine with no framework (D-004, D-038). This
adapter builds the same graph in LangGraph: one node per :class:`Stage`, a conditional
edge from each node to the stages :data:`TRANSITIONS` allows, and ``END`` for ``done``
and ``failed``. Each node calls :meth:`Orchestrator.step`, so the agents, the checks and
the failure handling are exactly the core ones; LangGraph only drives the loop. That
gives LangGraph users its tooling (streaming, visualisation, checkpointers) without a
second implementation to keep in sync.

LangGraph is imported only when a graph is built.
"""

from __future__ import annotations

from typing import Any, TypedDict

from expagent.agents.handoff import Question
from expagent.agents.orchestrator import (
    TRANSITIONS,
    Orchestrator,
    RunResult,
    RunState,
    Stage,
)

TERMINAL = (Stage.DONE, Stage.FAILED)


class GraphState(TypedDict):
    """LangGraph state: the orchestrator's run state, passed between nodes."""

    run: RunState


def build_graph(orchestrator: Orchestrator) -> Any:
    """Compile the orchestrator's stages into a LangGraph graph.

    Raises:
        ImportError: if LangGraph isn't installed.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise ImportError(
            'the LangGraph adapter needs langgraph: pip install "expagent[langgraph]"'
        ) from exc

    def node(state: GraphState) -> GraphState:
        orchestrator.step(state["run"])
        return {"run": state["run"]}

    def route(state: GraphState) -> str:
        return state["run"].stage.value

    graph = StateGraph(GraphState)
    for stage in TRANSITIONS:
        graph.add_node(stage.value, node)
    first = Stage.PLAN if orchestrator.config.use_planner else Stage.ANALYZE
    graph.add_edge(START, first.value)
    for stage, targets in TRANSITIONS.items():
        graph.add_conditional_edges(
            stage.value,
            route,
            {t.value: (END if t in TERMINAL else t.value) for t in targets},
        )
    return graph.compile()


def run_with_langgraph(
    orchestrator: Orchestrator, question: Question | str, *, recursion_limit: int = 50
) -> RunResult:
    """Run ``question`` through the LangGraph graph; same result as ``orchestrator.run``."""
    graph = build_graph(orchestrator)
    final = graph.invoke(
        {"run": orchestrator.start(question)}, config={"recursion_limit": recursion_limit}
    )
    return orchestrator.result(final["run"])


__all__ = ["TERMINAL", "GraphState", "build_graph", "run_with_langgraph"]
