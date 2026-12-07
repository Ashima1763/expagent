"""Adapter from :class:`~expagent.agents.messages.LLMRequest` to Anthropic's Messages API.

The ``anthropic`` SDK is an optional extra (``pip install "expagent[llm]"``) and is
imported only when :class:`AnthropicClient` has to build its own SDK client. The
translation functions are pure, so they are tested without the SDK or a network.

Mapping:

* the system prompt goes in the top-level ``system`` field;
* assistant tool calls become ``tool_use`` blocks, and tool results become
  ``tool_result`` blocks in the next user turn (with ``is_error``);
* consecutive turns with the same role are merged, so all results for one assistant
  turn arrive in a single user message, as the API requires.
"""

from __future__ import annotations

from typing import Any

from expagent.agents.adapters._common import get_field
from expagent.agents.llm import LLMError
from expagent.agents.messages import (
    LLMRequest,
    LLMResponse,
    Message,
    Role,
    StopReason,
    ToolCall,
    Usage,
)

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


def _blocks(msg: Message) -> list[dict[str, Any]]:
    if msg.role is Role.TOOL:
        return [
            {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
                "is_error": msg.is_error,
            }
        ]
    blocks: list[dict[str, Any]] = []
    if msg.content.strip():
        blocks.append({"type": "text", "text": msg.content})
    for call in msg.tool_calls:
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        )
    return blocks


def to_anthropic_messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    """Convert a conversation to Anthropic ``messages``, merging same-role turns."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = "assistant" if msg.role is Role.ASSISTANT else "user"
        blocks = _blocks(msg)
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    return out


def to_anthropic_kwargs(request: LLMRequest, model: str) -> dict[str, Any]:
    """Keyword arguments for ``client.messages.create``."""
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "messages": to_anthropic_messages(request.messages),
    }
    if request.system:
        kwargs["system"] = request.system
    if request.tools:
        kwargs["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in request.tools
        ]
    return kwargs


def from_anthropic_response(raw: Any) -> LLMResponse:
    """Convert an Anthropic ``Message`` (SDK object or dict) to an :class:`LLMResponse`.

    Raises:
        LLMError: if the response has no content list.
    """
    content = get_field(raw, "content")
    if content is None:
        raise LLMError("Anthropic response has no content")
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in content:
        kind = get_field(block, "type")
        if kind == "text":
            texts.append(get_field(block, "text", ""))
        elif kind == "tool_use":
            arguments = get_field(block, "input", {})
            parse_error = None
            if not isinstance(arguments, dict):
                parse_error = f"expected an object, got {type(arguments).__name__}"
                arguments = {}
            calls.append(
                ToolCall(
                    id=get_field(block, "id"),
                    name=get_field(block, "name"),
                    arguments=arguments,
                    parse_error=parse_error,
                )
            )
        # other block types (e.g. thinking) are not part of the reply text
    stop = _STOP_REASONS.get(get_field(raw, "stop_reason"), StopReason.OTHER)
    if calls and stop is not StopReason.MAX_TOKENS:
        stop = StopReason.TOOL_USE
    if stop is StopReason.TOOL_USE and not calls:
        stop = StopReason.OTHER
    usage = get_field(raw, "usage")
    return LLMResponse(
        content="\n".join(t for t in texts if t),
        tool_calls=tuple(calls),
        stop_reason=stop,
        usage=Usage(
            input_tokens=get_field(usage, "input_tokens", 0) or 0,
            output_tokens=get_field(usage, "output_tokens", 0) or 0,
        ),
        model=get_field(raw, "model", "") or "",
    )


class AnthropicClient:
    """An :class:`~expagent.agents.llm.LLMClient` backed by Anthropic's Messages API.

    Args:
        model: Model name to call (required: no default, so code never silently pins
            an outdated model).
        client: An existing ``anthropic.Anthropic`` client (or anything with
            ``messages.create``). Built from ``client_kwargs`` if omitted.
        **client_kwargs: Passed to ``anthropic.Anthropic`` (e.g. ``api_key``).

    Raises:
        ImportError: if no client is given and the ``anthropic`` package is missing.
    """

    def __init__(self, model: str, *, client: Any | None = None, **client_kwargs: Any) -> None:
        if not model:
            raise ValueError("model is required")
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    'AnthropicClient needs the anthropic package: pip install "expagent[llm]"'
                ) from exc
            client = anthropic.Anthropic(**client_kwargs)
        self.model = model
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request and return the normalised reply."""
        raw = self._client.messages.create(**to_anthropic_kwargs(request, self.model))
        return from_anthropic_response(raw)


__all__ = [
    "AnthropicClient",
    "from_anthropic_response",
    "to_anthropic_kwargs",
    "to_anthropic_messages",
]
