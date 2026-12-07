"""An append-only trace of everything the agents did.

The design goal is that every step is traceable (docs/DESIGN.md, section 1): which agent
called the model, which tools it ran with which arguments, what came back, and what was
handed to whom. :class:`Trace` collects those events in order and exports them as
records or JSON lines for the decision memo's appendix and for debugging benchmark runs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.messages import LLMResponse, Usage
from expagent.agents.tools import ToolOutcome


class EventKind(StrEnum):
    """What a trace event records."""

    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    HANDOFF = "handoff"
    NOTE = "note"


class TraceEvent(BaseModel):
    """One step in a run.

    Attributes:
        index: Position in the trace, from 0.
        agent: Agent that produced the event.
        kind: What kind of step it was.
        summary: One line for a human reader.
        data: JSON-serialisable details.
    """

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    agent: str = Field(min_length=1)
    kind: EventKind
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class Trace:
    """Ordered events from one run of one or more agents."""

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[TraceEvent]:
        return iter(self._events)

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        """All events, oldest first."""
        return tuple(self._events)

    def record(
        self, agent: str, kind: EventKind | str, summary: str, **data: Any
    ) -> TraceEvent:
        """Append an event and return it. ``data`` must be JSON-serialisable."""
        json.dumps(data)  # fail at record time, not at export time
        event = TraceEvent(
            index=len(self._events), agent=agent, kind=EventKind(kind), summary=summary, data=data
        )
        self._events.append(event)
        return event

    def record_llm_call(self, agent: str, response: LLMResponse) -> TraceEvent:
        """Record one model reply: its text, tool calls, stop reason and usage."""
        names = [c.name for c in response.tool_calls]
        summary = f"{response.model or 'llm'} -> {response.stop_reason}"
        if names:
            summary += f" ({', '.join(names)})"
        return self.record(
            agent,
            EventKind.LLM_CALL,
            summary,
            model=response.model,
            stop_reason=str(response.stop_reason),
            content=response.content,
            tool_calls=[c.model_dump() for c in response.tool_calls],
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def record_tool_outcome(self, agent: str, outcome: ToolOutcome) -> TraceEvent:
        """Record one executed tool call and what it returned."""
        status = f"error ({outcome.error_type})" if outcome.is_error else "ok"
        return self.record(
            agent,
            EventKind.TOOL_CALL,
            f"{outcome.call.name} -> {status}",
            tool=outcome.call.name,
            call_id=outcome.call.id,
            arguments=outcome.call.arguments,
            output=outcome.output,
            is_error=outcome.is_error,
            error_type=outcome.error_type,
            truncated=outcome.truncated,
            elapsed_ms=round(outcome.elapsed_ms, 3),
        )

    def filter(
        self, *, agent: str | None = None, kind: EventKind | str | None = None
    ) -> list[TraceEvent]:
        """Events from one agent and/or of one kind."""
        wanted = None if kind is None else EventKind(kind)
        return [
            e
            for e in self._events
            if (agent is None or e.agent == agent) and (wanted is None or e.kind is wanted)
        ]

    def usage(self, agent: str | None = None) -> Usage:
        """Tokens used by every model call (or one agent's calls)."""
        total = Usage()
        for e in self.filter(agent=agent, kind=EventKind.LLM_CALL):
            total += Usage(
                input_tokens=e.data["input_tokens"], output_tokens=e.data["output_tokens"]
            )
        return total

    def to_records(self) -> list[dict[str, Any]]:
        """Events as plain dicts (JSON-ready)."""
        return [e.model_dump(mode="json") for e in self._events]

    def to_jsonl(self, path: str | Path | None = None) -> str:
        """Events as JSON lines; also written to ``path`` if given."""
        text = "".join(json.dumps(r) + "\n" for r in self.to_records())
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


__all__ = ["EventKind", "Trace", "TraceEvent"]
