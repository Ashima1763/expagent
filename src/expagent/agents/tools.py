"""A registry of typed tools that agents can call.

A :class:`Tool` is a plain Python function with one pydantic argument model. The model's
JSON schema is what the LLM sees, and the same model validates whatever the LLM sends
back before the function runs. :meth:`ToolRegistry.execute` never raises for a bad call
(D-027): an unknown tool, arguments that fail validation, or an exception inside the
tool all come back as an error :class:`ToolOutcome` that the agent can read and correct
on its next turn. The raw return value is kept on the outcome, so an agent can build its
typed output from it without re-parsing text.
"""

from __future__ import annotations

import difflib
import inspect
import json
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, get_type_hints

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from expagent.agents.messages import TOOL_NAME_PATTERN, Message, ToolCall, ToolSpec

ValueT = TypeVar("ValueT")

DEFAULT_MAX_OUTPUT_CHARS = 8_000
"""Tool output longer than this is cut before it goes back to the model."""


class ToolOutcome(BaseModel):
    """What happened when one tool call was executed.

    Attributes:
        call: The call that was executed.
        output: Text sent back to the model (a result, or an error it can act on).
        is_error: True if the tool didn't run successfully.
        error_type: Kind of failure: ``unknown_tool``, ``invalid_arguments`` or the name
            of the exception the tool raised.
        truncated: True if ``output`` was cut to the registry's size limit.
        elapsed_ms: Wall-clock time of the tool function.
        value: The tool's raw return value (``None`` on error). Not serialised.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    call: ToolCall
    output: str
    is_error: bool = False
    error_type: str | None = None
    truncated: bool = False
    elapsed_ms: float = Field(default=0.0, ge=0)
    value: Any = Field(default=None, exclude=True, repr=False)

    def to_message(self) -> Message:
        """The outcome as a tool-result message for the conversation."""
        return Message.tool_result(self.call.id, self.output, is_error=self.is_error)


@dataclass(frozen=True)
class Tool:
    """A function an agent can call.

    Attributes:
        name: Identifier the model calls the tool by.
        description: What it does and when to use it; this is the model's only guide.
        input_model: Pydantic model of the arguments. Use ``extra="forbid"`` so a
            misspelt argument is reported instead of ignored.
        func: Called with one validated ``input_model`` instance.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    func: Callable[[Any], Any]

    def __post_init__(self) -> None:
        if not re.fullmatch(TOOL_NAME_PATTERN, self.name):
            raise ValueError(f"invalid tool name {self.name!r}: use 1-64 of [a-zA-Z0-9_-]")
        if not self.description.strip():
            raise ValueError(f"tool {self.name!r} needs a description")
        if not (isinstance(self.input_model, type) and issubclass(self.input_model, BaseModel)):
            raise TypeError(f"tool {self.name!r}: input_model must be a pydantic model class")

    def spec(self) -> ToolSpec:
        """The description the model sees."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.input_model.model_json_schema(),
        )


def render_output(value: Any) -> str:
    """Turn a tool's return value into text for the model.

    In order of preference: a string as is; an object's own ``to_text()`` (e.g. a
    :class:`~expagent.warehouse.QueryResult`); a pydantic model as JSON, preceded by its
    one-line ``summary()`` if it has one (so the model reads the verdict, such as "SRM
    detected", from tested code instead of comparing numbers itself); a DataFrame as
    CSV; anything else as JSON (with ``str`` for values JSON can't hold).
    """
    if isinstance(value, str):
        return value
    to_text = getattr(value, "to_text", None)
    if callable(to_text):
        return str(to_text())
    if isinstance(value, BaseModel):
        summary = getattr(value, "summary", None)
        body = value.model_dump_json()
        return f"{summary()}\n{body}" if callable(summary) else body
    if isinstance(value, pd.DataFrame):
        return value.to_csv(index=False)
    return json.dumps(value, default=str)


def _format_validation_error(exc: ValidationError) -> str:
    problems = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "(arguments)"
        problems.append(f"{loc}: {err['msg']}")
    return "; ".join(problems)


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    note = f"\n... [output truncated: {len(text):,} characters, first {limit:,} shown]"
    return text[:limit] + note, True


class ToolRegistry:
    """Named tools, their specs for the model, and safe execution of tool calls.

    Args:
        tools: Tools to register up front.
        max_output_chars: Longest tool output sent back to the model.
    """

    def __init__(
        self, tools: Iterable[Tool] = (), *, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    ) -> None:
        if max_output_chars < 1:
            raise ValueError(f"max_output_chars must be >= 1, got {max_output_chars}")
        self.max_output_chars = max_output_chars
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> Tool:
        """Add a tool.

        Raises:
            ValueError: if a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def tool(
        self, name: str | None = None, *, description: str | None = None
    ) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
        """Decorator that registers a function as a tool.

        The function takes one parameter annotated with a pydantic model. The name
        defaults to the function's name and the description to its docstring.
        """

        def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
            self.register(
                Tool(
                    name=name or func.__name__,
                    description=description or inspect.cleandoc(func.__doc__ or ""),
                    input_model=_input_model_of(func),
                    func=func,
                )
            )
            return func

        return decorator

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    @property
    def names(self) -> list[str]:
        """Registered tool names, in registration order."""
        return list(self._tools)

    def get(self, name: str) -> Tool:
        """The tool called ``name``.

        Raises:
            KeyError: if there is none, with close matches in the message.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(self._unknown_message(name)) from None

    def specs(self, names: Sequence[str] | None = None) -> tuple[ToolSpec, ...]:
        """Specs of all tools, or of ``names`` in that order, for an LLM request."""
        chosen = self.names if names is None else list(names)
        return tuple(self.get(n).spec() for n in chosen)

    def subset(self, names: Sequence[str]) -> ToolRegistry:
        """A registry with only ``names``, so each agent sees only the tools it needs."""
        return ToolRegistry(
            (self.get(n) for n in names), max_output_chars=self.max_output_chars
        )

    def execute(self, call: ToolCall) -> ToolOutcome:
        """Run one tool call. Never raises for problems the model caused or can fix."""
        if call.name not in self._tools:
            return self._error(call, "unknown_tool", self._unknown_message(call.name))
        if call.parse_error is not None:
            return self._error(
                call,
                "invalid_arguments",
                f"arguments for {call.name!r} were not a JSON object: {call.parse_error}",
            )
        tool = self._tools[call.name]
        try:
            args = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            message = f"invalid arguments for {call.name!r}: {_format_validation_error(exc)}"
            return self._error(call, "invalid_arguments", message)

        start = time.perf_counter()
        try:
            value = tool.func(args)
        except Exception as exc:  # reported to the model, which can retry or change course
            elapsed = (time.perf_counter() - start) * 1_000
            message = f"{call.name} failed with {type(exc).__name__}: {exc}"
            return self._error(call, type(exc).__name__, message, elapsed_ms=elapsed)
        elapsed = (time.perf_counter() - start) * 1_000
        output, truncated = _truncate(render_output(value), self.max_output_chars)
        return ToolOutcome(
            call=call, output=output, truncated=truncated, elapsed_ms=elapsed, value=value
        )

    def execute_all(self, calls: Iterable[ToolCall]) -> list[ToolOutcome]:
        """Run several calls in order (one model turn can request more than one)."""
        return [self.execute(c) for c in calls]

    def _unknown_message(self, name: str) -> str:
        message = f"unknown tool {name!r}"
        close = difflib.get_close_matches(name, self.names, n=3)
        if close:
            message += f"; did you mean {', '.join(repr(c) for c in close)}?"
        return message + f" Available tools: {', '.join(self.names) or '(none)'}."

    def _error(
        self, call: ToolCall, error_type: str, message: str, *, elapsed_ms: float = 0.0
    ) -> ToolOutcome:
        output, truncated = _truncate(message, self.max_output_chars)
        return ToolOutcome(
            call=call,
            output=output,
            is_error=True,
            error_type=error_type,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )


def last_value(
    outcomes: Sequence[ToolOutcome], name: str, kind: type[ValueT], **arguments: object
) -> ValueT | None:
    """The raw value of the most recent successful call of ``name`` with these arguments.

    Only calls whose arguments include every given ``key=value`` pair, and whose value
    is an instance of ``kind``, count. Agents use this to build their typed output from
    what their tools returned.
    """
    for outcome in reversed(outcomes):
        if outcome.is_error or outcome.call.name != name:
            continue
        args = outcome.call.arguments
        if all(args.get(k) == v for k, v in arguments.items()) and isinstance(
            outcome.value, kind
        ):
            return outcome.value
    return None


def _input_model_of(func: Callable[[Any], Any]) -> type[BaseModel]:
    params = list(inspect.signature(func).parameters.values())
    if len(params) != 1:
        raise TypeError(f"tool function {func.__name__!r} must take exactly one parameter")
    hints = get_type_hints(func)
    model = hints.get(params[0].name)
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise TypeError(
            f"tool function {func.__name__!r}: annotate its parameter with a pydantic model"
        )
    return model


__all__ = [
    "DEFAULT_MAX_OUTPUT_CHARS",
    "Tool",
    "ToolOutcome",
    "ToolRegistry",
    "last_value",
    "render_output",
]
