"""Typed messages: the conversation between an agent and its LLM.

Every provider (Anthropic, OpenAI, the scripted test double) speaks this one format, and
the adapters translate it at the edge (D-026). The types are frozen and validated, so a
malformed conversation fails here with a clear message instead of as an opaque 400 from
a provider:

* :class:`Message` is one turn: a user prompt, an assistant reply (text and/or tool
  calls) or the result of one tool call.
* :class:`ToolCall` is a request from the model to run a registered tool.
* :class:`ToolSpec` describes a tool to the model (name, description, JSON schema).
* :class:`LLMRequest` and :class:`LLMResponse` are one round trip, with token
  :class:`Usage` for cost accounting.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

TOOL_NAME_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
"""Tool names both Anthropic and OpenAI accept."""


class Role(StrEnum):
    """Who wrote a message. The system prompt lives on :class:`LLMRequest`."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class StopReason(StrEnum):
    """Why the model stopped, normalised across providers."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


class ToolCall(BaseModel):
    """A request from the model to run one tool.

    Attributes:
        id: Provider-assigned id; the tool's result must quote it.
        name: Name of the tool to run.
        arguments: Parsed JSON arguments.
        parse_error: Set by an adapter when the provider's arguments weren't a JSON
            object; the registry then reports the error back instead of running the tool.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    parse_error: str | None = None


class Message(BaseModel):
    """One turn of a conversation.

    Use the constructors :meth:`user`, :meth:`assistant` and :meth:`tool_result`; the
    validator rejects combinations no provider accepts (tool calls on a user message, a
    tool result without the id of the call it answers, an empty assistant turn, ...).
    """

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False

    @model_validator(mode="after")
    def _check_shape(self) -> Message:
        if self.tool_calls and self.role is not Role.ASSISTANT:
            raise ValueError("only assistant messages can carry tool calls")
        if (self.tool_call_id is not None) != (self.role is Role.TOOL):
            raise ValueError("tool_call_id is required on tool messages and only there")
        if self.is_error and self.role is not Role.TOOL:
            raise ValueError("is_error only applies to tool results")
        if self.role is Role.USER and not self.content.strip():
            raise ValueError("a user message needs non-empty content")
        if self.role is Role.ASSISTANT and not (self.content.strip() or self.tool_calls):
            raise ValueError("an assistant message needs content or tool calls")
        ids = [c.id for c in self.tool_calls]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate tool call ids in one message: {ids}")
        return self

    @classmethod
    def user(cls, content: str) -> Message:
        """A user (or orchestrator) prompt."""
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: Sequence[ToolCall] = ()) -> Message:
        """A model reply: text, tool calls, or both."""
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tuple(tool_calls))

    @classmethod
    def tool_result(cls, tool_call_id: str, content: str, *, is_error: bool = False) -> Message:
        """The output of the tool call with id ``tool_call_id``."""
        return cls(role=Role.TOOL, content=content, tool_call_id=tool_call_id, is_error=is_error)


class ToolSpec(BaseModel):
    """How a tool is described to the model.

    Attributes:
        name: Identifier the model calls the tool by.
        description: What the tool does and when to use it.
        parameters: JSON schema of the arguments (an object schema).
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    description: str = Field(min_length=1)
    parameters: dict[str, Any]

    @model_validator(mode="after")
    def _object_schema(self) -> ToolSpec:
        if self.parameters.get("type") != "object":
            raise ValueError(f"tool {self.name!r}: parameters must be a JSON object schema")
        return self


class Usage(BaseModel):
    """Token counts for one call (or a sum of calls)."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


def check_tool_pairing(messages: Sequence[Message]) -> None:
    """Check that every tool call is answered, exactly once, right after it is made.

    Both providers require the turn after an assistant message with tool calls to hold
    a result for each call, and reject results that answer nothing.

    Raises:
        ValueError: describing the first violation.
    """
    pending: set[str] = set()
    for i, msg in enumerate(messages):
        if msg.role is Role.TOOL:
            if msg.tool_call_id not in pending:
                raise ValueError(
                    f"message {i}: tool result for {msg.tool_call_id!r} doesn't answer "
                    "a call from the preceding assistant message (or answers it twice)"
                )
            pending.discard(msg.tool_call_id)
            continue
        if pending:
            raise ValueError(f"message {i}: tool call(s) {sorted(pending)} were never answered")
        if msg.role is Role.ASSISTANT:
            pending = {c.id for c in msg.tool_calls}
    if pending:
        raise ValueError(f"tool call(s) {sorted(pending)} at the end were never answered")


class LLMRequest(BaseModel):
    """Everything an :class:`~expagent.agents.llm.LLMClient` needs for one call.

    Attributes:
        system: System prompt (role, rules, schema of the expected output).
        messages: The conversation so far; starts with a user message.
        tools: Tools the model may call.
        max_tokens: Cap on the reply length.
        temperature: Sampling temperature, 0 for the most deterministic reply. Limited
            to [0, 1], the range every supported provider accepts.
    """

    model_config = ConfigDict(frozen=True)

    system: str = ""
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = ()
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_conversation(self) -> LLMRequest:
        if self.messages[0].role is not Role.USER:
            raise ValueError("the conversation must start with a user message")
        check_tool_pairing(self.messages)
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate tool names: {names}")
        return self


class LLMResponse(BaseModel):
    """One reply from a model.

    Attributes:
        content: Text of the reply (may be empty when the model only calls tools).
        tool_calls: Tools the model asked to run, in order.
        stop_reason: Why generation stopped.
        usage: Tokens used by this call.
        model: Model that produced the reply.
    """

    model_config = ConfigDict(frozen=True)

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: StopReason = StopReason.END_TURN
    usage: Usage = Field(default_factory=Usage)
    model: str = ""

    @model_validator(mode="after")
    def _check_stop(self) -> LLMResponse:
        if self.stop_reason is StopReason.TOOL_USE and not self.tool_calls:
            raise ValueError("stop_reason is tool_use but the response has no tool calls")
        return self

    def to_message(self) -> Message:
        """The reply as an assistant turn, to append to the conversation."""
        return Message.assistant(self.content, self.tool_calls)


__all__ = [
    "TOOL_NAME_PATTERN",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "Role",
    "StopReason",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "check_tool_pairing",
]
