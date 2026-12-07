"""Typed hand-offs between agents.

Agents never pass free text to each other. Each hand-off is a :class:`Handoff` envelope
(who sent it, who receives it) around a pydantic payload, so the receiving agent gets a
validated object and the trace records exactly what crossed each edge of the graph.

Payload types are added with the agents that produce them (the Planner's design spec on
Day 11, the Analyst's analysis on Day 10, and so on). :class:`Question`, the input to
the whole pipeline, is defined here.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgentName(StrEnum):
    """The participants in the graph. ``user`` is the person (or harness) asking."""

    USER = "user"
    PLANNER = "planner"
    DATA = "data"
    ANALYST = "analyst"
    CRITIC = "critic"
    REPORTER = "reporter"


class Question(BaseModel):
    """An experimentation question in plain language, the input to the pipeline.

    Attributes:
        text: The question, e.g. "Did the new referral reward lift completed rides?".
        experiment_id: The experiment it is about, if the asker knows it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    experiment_id: str | None = Field(default=None, min_length=1)


PayloadT = TypeVar("PayloadT", bound=BaseModel)


class Handoff(BaseModel, Generic[PayloadT]):
    """A typed message from one agent to another.

    Parametrise it with the payload type to validate on receipt, e.g.
    ``Handoff[Question].model_validate(data)``.

    Attributes:
        sender: Agent that produced the payload.
        recipient: Agent it is for.
        payload: The validated content.
        note: Optional free-text context (e.g. why the Critic sent work back).
    """

    model_config = ConfigDict(frozen=True)

    sender: AgentName
    recipient: AgentName
    payload: PayloadT
    note: str = ""

    @model_validator(mode="after")
    def _distinct_agents(self) -> Handoff[PayloadT]:
        if self.sender == self.recipient:
            raise ValueError(f"an agent can't hand off to itself ({self.sender})")
        return self


__all__ = ["AgentName", "Handoff", "PayloadT", "Question"]
