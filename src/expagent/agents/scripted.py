"""A deterministic, offline LLM for tests: replies come from a script, not a model.

:class:`ScriptedLLM` plays back a list of steps, one per call. A step is a fixed
:class:`~expagent.agents.messages.LLMResponse`, a plain string (a text reply) or a
function of the request, which lets a script react to what the tools returned (for
example, read a p-value from the last tool result and phrase the verdict from it). Every
request is recorded, so tests can check what an agent actually sent.

Token usage is *estimated* (about four characters per token) so that cost accounting
code paths run in tests; the numbers are not a tokenizer's.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from expagent.agents.llm import LLMError
from expagent.agents.messages import (
    LLMRequest,
    LLMResponse,
    Role,
    StopReason,
    ToolCall,
    Usage,
)

ScriptStep = LLMResponse | str | Callable[[LLMRequest], LLMResponse | str]
"""One scripted reply: a response, a text reply, or a function of the request."""

CHARS_PER_TOKEN = 4


class ScriptExhaustedError(LLMError):
    """The agent made more calls than the script has steps."""


def reply(text: str) -> LLMResponse:
    """A plain text reply that ends the turn."""
    return LLMResponse(content=text, stop_reason=StopReason.END_TURN)


def tool_use(*calls: tuple[str, Mapping[str, Any]], text: str = "") -> LLMResponse:
    """A reply that calls one or more tools, e.g. ``tool_use(("run_sql", {"sql": ...}))``.

    Call ids are placeholders (``call_0``, ``call_1``, ...); :class:`ScriptedLLM`
    renumbers them so they are unique across the conversation.
    """
    if not calls:
        raise ValueError("tool_use needs at least one (name, arguments) pair")
    tool_calls = tuple(
        ToolCall(id=f"call_{i}", name=name, arguments=dict(args))
        for i, (name, args) in enumerate(calls)
    )
    return LLMResponse(content=text, tool_calls=tool_calls, stop_reason=StopReason.TOOL_USE)


def estimate_tokens(text: str) -> int:
    """A rough token count: one token per four characters, rounded up."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _request_text(request: LLMRequest) -> str:
    parts = [request.system]
    for msg in request.messages:
        parts.append(msg.content)
        parts += [json.dumps(c.arguments, sort_keys=True) for c in msg.tool_calls]
    parts += [json.dumps(t.model_dump(), sort_keys=True) for t in request.tools]
    return "".join(parts)


class ScriptedLLM:
    """An :class:`~expagent.agents.llm.LLMClient` that plays back scripted replies.

    Args:
        steps: Replies, used in order, one per :meth:`complete` call.
        model: Model name reported on every response.
        renumber_tool_ids: Give every tool call a unique id (``toolu_0001``, ...) in the
            order they are returned. Turn off to keep the ids written in the script.
        check_tools: Raise if a scripted reply calls a tool the request didn't offer.
            This catches scripts that drift from the agent's real tool list.

    Attributes:
        requests: Every request received, in order.
    """

    def __init__(
        self,
        steps: Iterable[ScriptStep],
        *,
        model: str = "scripted",
        renumber_tool_ids: bool = True,
        check_tools: bool = True,
    ) -> None:
        self._steps: list[ScriptStep] = list(steps)
        self.model = model
        self.renumber_tool_ids = renumber_tool_ids
        self.check_tools = check_tools
        self.requests: list[LLMRequest] = []
        self._next_tool_id = 1

    @property
    def calls(self) -> int:
        """Number of calls made so far."""
        return len(self.requests)

    @property
    def remaining(self) -> int:
        """Steps not used yet."""
        return len(self._steps) - self.calls

    @property
    def exhausted(self) -> bool:
        """True once every step has been used."""
        return self.remaining == 0

    def assert_exhausted(self) -> None:
        """Raise if the agent stopped before using the whole script."""
        if not self.exhausted:
            raise AssertionError(
                f"the agent made {self.calls} call(s) but the script has {len(self._steps)}"
            )

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return the next scripted reply.

        Raises:
            ScriptExhaustedError: if every step has been used.
            LLMError: if a step returns something other than a response or a string, or
                (with ``check_tools``) calls a tool the request didn't offer.
        """
        if self.exhausted:
            last = request.messages[-1]
            raise ScriptExhaustedError(
                f"script exhausted after {len(self._steps)} step(s); the agent made another "
                f"call whose last message was {last.role}: {last.content[:200]!r}"
            )
        step = self._steps[self.calls]
        self.requests.append(request)
        produced = step(request) if callable(step) else step
        if isinstance(produced, str):
            produced = reply(produced)
        if not isinstance(produced, LLMResponse):
            raise LLMError(
                f"script step {self.calls - 1} returned {type(produced).__name__}, "
                "expected an LLMResponse or str"
            )
        if self.check_tools:
            offered = {t.name for t in request.tools}
            unknown = [c.name for c in produced.tool_calls if c.name not in offered]
            if unknown:
                raise LLMError(
                    f"script step {self.calls - 1} calls tool(s) {unknown} that the request "
                    f"didn't offer (offered: {sorted(offered)})"
                )
        return self._finalise(produced, request)

    def _finalise(self, response: LLMResponse, request: LLMRequest) -> LLMResponse:
        calls = response.tool_calls
        if self.renumber_tool_ids and calls:
            renumbered = []
            for call in calls:
                new_id = f"toolu_{self._next_tool_id:04d}"
                renumbered.append(call.model_copy(update={"id": new_id}))
                self._next_tool_id += 1
            calls = tuple(renumbered)
        output_text = response.content + "".join(json.dumps(c.arguments) for c in calls)
        usage = Usage(
            input_tokens=estimate_tokens(_request_text(request)),
            output_tokens=estimate_tokens(output_text),
        )
        return response.model_copy(
            update={"tool_calls": calls, "usage": usage, "model": self.model}
        )


def last_tool_results(request: LLMRequest) -> list[str]:
    """Contents of the tool results at the end of a request's conversation.

    Handy inside a function step: ``lambda req: f"p = {last_tool_results(req)[0]}"``.
    """
    results: list[str] = []
    for msg in reversed(request.messages):
        if msg.role is not Role.TOOL:
            break
        results.append(msg.content)
    return results[::-1]


__all__ = [
    "CHARS_PER_TOKEN",
    "ScriptExhaustedError",
    "ScriptStep",
    "ScriptedLLM",
    "estimate_tokens",
    "last_tool_results",
    "reply",
    "tool_use",
]
