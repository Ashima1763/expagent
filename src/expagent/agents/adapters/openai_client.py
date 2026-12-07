"""Adapter from :class:`~expagent.agents.messages.LLMRequest` to OpenAI's Chat Completions API.

The ``openai`` SDK is an optional extra (``pip install "expagent[llm]"``) and is imported
only when :class:`OpenAIClient` has to build its own SDK client. The translation
functions are pure, so they are tested without the SDK or a network.

Mapping:

* the system prompt becomes a leading ``system`` message;
* assistant tool calls become ``tool_calls`` of type ``function`` with JSON-encoded
  arguments, and tool results become ``tool`` messages. The API has no error flag on a
  tool result, so failed calls are prefixed with ``ERROR:``;
* returned arguments are decoded from JSON. Arguments that aren't a JSON object are
  kept as a ``parse_error`` on the call, and the tool registry reports it to the model
  instead of running the tool.
"""

from __future__ import annotations

import json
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

ERROR_PREFIX = "ERROR: "

_STOP_REASONS = {
    "stop": StopReason.END_TURN,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}


def _message(msg: Message) -> dict[str, Any]:
    if msg.role is Role.USER:
        return {"role": "user", "content": msg.content}
    if msg.role is Role.TOOL:
        content = ERROR_PREFIX + msg.content if msg.is_error else msg.content
        return {"role": "tool", "tool_call_id": msg.tool_call_id, "content": content}
    out: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in msg.tool_calls
        ]
    return out


def to_openai_messages(request: LLMRequest) -> list[dict[str, Any]]:
    """Convert the system prompt and conversation to OpenAI ``messages``."""
    out = [{"role": "system", "content": request.system}] if request.system else []
    return out + [_message(m) for m in request.messages]


def to_openai_kwargs(request: LLMRequest, model: str) -> dict[str, Any]:
    """Keyword arguments for ``client.chat.completions.create``."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": to_openai_messages(request),
        "max_completion_tokens": request.max_tokens,
        "temperature": request.temperature,
    }
    if request.tools:
        kwargs["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in request.tools
        ]
    return kwargs


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, dict):
        return raw, None
    if not raw:
        return {}, None
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        return {}, f"invalid JSON ({exc}): {str(raw)[:200]!r}"
    if not isinstance(value, dict):
        return {}, f"expected an object, got {type(value).__name__}"
    return value, None


def from_openai_response(raw: Any) -> LLMResponse:
    """Convert a ``ChatCompletion`` (SDK object or dict) to an :class:`LLMResponse`.

    Raises:
        LLMError: if the response has no choices.
    """
    choices = get_field(raw, "choices")
    if not choices:
        raise LLMError("OpenAI response has no choices")
    choice = choices[0]
    message = get_field(choice, "message")
    calls = []
    for call in get_field(message, "tool_calls", []) or []:
        if get_field(call, "type", "function") != "function":
            continue  # only function tools are offered
        function = get_field(call, "function")
        arguments, parse_error = _parse_arguments(get_field(function, "arguments"))
        calls.append(
            ToolCall(
                id=get_field(call, "id"),
                name=get_field(function, "name"),
                arguments=arguments,
                parse_error=parse_error,
            )
        )
    stop = _STOP_REASONS.get(get_field(choice, "finish_reason"), StopReason.OTHER)
    if calls and stop is not StopReason.MAX_TOKENS:
        stop = StopReason.TOOL_USE
    if stop is StopReason.TOOL_USE and not calls:
        stop = StopReason.OTHER
    usage = get_field(raw, "usage")
    return LLMResponse(
        content=get_field(message, "content", "") or "",
        tool_calls=tuple(calls),
        stop_reason=stop,
        usage=Usage(
            input_tokens=get_field(usage, "prompt_tokens", 0) or 0,
            output_tokens=get_field(usage, "completion_tokens", 0) or 0,
        ),
        model=get_field(raw, "model", "") or "",
    )


class OpenAIClient:
    """An :class:`~expagent.agents.llm.LLMClient` backed by OpenAI's Chat Completions API.

    Args:
        model: Model name to call (required: no default, so code never silently pins
            an outdated model).
        client: An existing ``openai.OpenAI`` client (or anything with
            ``chat.completions.create``). Built from ``client_kwargs`` if omitted.
        **client_kwargs: Passed to ``openai.OpenAI`` (e.g. ``api_key``, ``base_url``
            for an OpenAI-compatible server).

    Raises:
        ImportError: if no client is given and the ``openai`` package is missing.
    """

    def __init__(self, model: str, *, client: Any | None = None, **client_kwargs: Any) -> None:
        if not model:
            raise ValueError("model is required")
        if client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    'OpenAIClient needs the openai package: pip install "expagent[llm]"'
                ) from exc
            client = openai.OpenAI(**client_kwargs)
        self.model = model
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request and return the normalised reply."""
        raw = self._client.chat.completions.create(**to_openai_kwargs(request, self.model))
        return from_openai_response(raw)


__all__ = [
    "ERROR_PREFIX",
    "OpenAIClient",
    "from_openai_response",
    "to_openai_kwargs",
    "to_openai_messages",
]
