"""The tool-use loop every agent runs: ask the model, run its tool calls, repeat.

:func:`run_tool_loop` sends the conversation to an
:class:`~expagent.agents.llm.LLMClient`; if the reply calls tools, it runs them through
a :class:`~expagent.agents.tools.ToolRegistry`, appends the results and asks again. It
stops when the model ends its turn, or after ``max_steps`` model calls, so a model that
keeps calling tools can't loop forever. Every call and tool result can be recorded on a
:class:`~expagent.agents.trace.Trace`.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from expagent.agents.llm import LLMClient, LLMError
from expagent.agents.messages import LLMRequest, LLMResponse, Message, StopReason, Usage
from expagent.agents.tools import ToolOutcome, ToolRegistry
from expagent.agents.trace import Trace


class LoopStop(StrEnum):
    """Why the loop ended."""

    END_TURN = "end_turn"
    MAX_STEPS = "max_steps"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


_STOP_FOR = {
    StopReason.END_TURN: LoopStop.END_TURN,
    StopReason.MAX_TOKENS: LoopStop.MAX_TOKENS,
    StopReason.REFUSAL: LoopStop.REFUSAL,
    StopReason.OTHER: LoopStop.OTHER,
}


class LoopResult(BaseModel):
    """Everything that happened in one run of the loop.

    Attributes:
        messages: The whole conversation, including the input messages.
        responses: Every model reply, in order.
        outcomes: Every executed tool call, in order.
        stop: Why the loop ended.
    """

    model_config = ConfigDict(frozen=True)

    messages: tuple[Message, ...]
    responses: tuple[LLMResponse, ...]
    outcomes: tuple[ToolOutcome, ...]
    stop: LoopStop

    @property
    def final_text(self) -> str:
        """Text of the last model reply."""
        return self.responses[-1].content if self.responses else ""

    @property
    def steps(self) -> int:
        """Number of model calls."""
        return len(self.responses)

    @property
    def usage(self) -> Usage:
        """Tokens used across all model calls."""
        total = Usage()
        for r in self.responses:
            total += r.usage
        return total

    @property
    def errors(self) -> tuple[ToolOutcome, ...]:
        """Tool calls that failed."""
        return tuple(o for o in self.outcomes if o.is_error)

    @property
    def completed(self) -> bool:
        """True if the model ended its turn normally."""
        return self.stop is LoopStop.END_TURN


def run_tool_loop(
    llm: LLMClient,
    messages: Sequence[Message] | str,
    *,
    registry: ToolRegistry | None = None,
    system: str = "",
    max_steps: int = 8,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    trace: Trace | None = None,
    agent: str = "agent",
) -> LoopResult:
    """Run the model with tools until it ends its turn or hits a limit.

    Args:
        llm: The model client.
        messages: The conversation so far, or a single user prompt.
        registry: Tools the model may call; ``None`` offers none.
        system: System prompt.
        max_steps: Most model calls. When the last allowed call still asks for tools,
            those tools are run and the loop stops with ``LoopStop.MAX_STEPS``.
        max_tokens: Reply length cap per call.
        temperature: Sampling temperature.
        trace: Where to record each model call and tool result.
        agent: Name recorded on trace events.

    A reply cut off by ``max_tokens`` stops the loop. Any tool calls in it are not run,
    because their arguments may be incomplete.

    Raises:
        LLMError: if the client returns something other than an ``LLMResponse``.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    convo = [Message.user(messages)] if isinstance(messages, str) else list(messages)
    tools = registry if registry is not None else ToolRegistry()
    specs = tools.specs()
    responses: list[LLMResponse] = []
    outcomes: list[ToolOutcome] = []

    def result(stop: LoopStop) -> LoopResult:
        return LoopResult(
            messages=tuple(convo),
            responses=tuple(responses),
            outcomes=tuple(outcomes),
            stop=stop,
        )

    for _ in range(max_steps):
        request = LLMRequest(
            system=system,
            messages=tuple(convo),
            tools=specs,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        response = llm.complete(request)
        if not isinstance(response, LLMResponse):
            raise LLMError(f"{type(llm).__name__}.complete returned {type(response).__name__}")
        responses.append(response)
        if trace is not None:
            trace.record_llm_call(agent, response)

        if response.stop_reason is StopReason.MAX_TOKENS:
            if response.content.strip() and not response.tool_calls:
                convo.append(response.to_message())
            return result(LoopStop.MAX_TOKENS)
        if response.content.strip() or response.tool_calls:
            convo.append(response.to_message())
        if not response.tool_calls:
            return result(_STOP_FOR.get(response.stop_reason, LoopStop.OTHER))

        for outcome in tools.execute_all(response.tool_calls):
            outcomes.append(outcome)
            convo.append(outcome.to_message())
            if trace is not None:
                trace.record_tool_outcome(agent, outcome)

    return result(LoopStop.MAX_STEPS)


__all__ = ["LoopResult", "LoopStop", "run_tool_loop"]
