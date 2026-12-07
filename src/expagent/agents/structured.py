"""Typed output from free-text model replies.

Agents ask the model to answer with a JSON object matching a pydantic model, then parse
the reply with :func:`parse_model`. Models often wrap JSON in a Markdown fence or add a
sentence around it, so :func:`extract_json` finds the object first. A reply that still
doesn't parse raises :class:`StructuredOutputError`, whose message is written so it can
be sent straight back to the model as a correction prompt.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n?```", re.DOTALL)


class StructuredOutputError(ValueError):
    """The reply didn't contain a valid object of the expected type."""


def extract_json(text: str) -> Any:
    """The first JSON value in ``text``.

    Tries, in order: the whole text, the contents of each fenced code block, and the
    first ``{`` or ``[`` from which a complete JSON value can be decoded.

    Raises:
        StructuredOutputError: if no JSON value is found.
    """
    stripped = text.strip()
    candidates = [stripped] + [m.group(1).strip() for m in _FENCE.finditer(text)]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[{\[]", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        return value
    raise StructuredOutputError(
        "the reply contained no JSON; answer with a single JSON object and nothing else"
    )


def parse_model(text: str, model: type[ModelT]) -> ModelT:
    """Parse a model reply into ``model``.

    Raises:
        StructuredOutputError: if there is no JSON object or it fails validation; the
            message lists each problem by field.
    """
    data = extract_json(text)
    if not isinstance(data, dict):
        raise StructuredOutputError(
            f"expected a JSON object for {model.__name__}, got {type(data).__name__}"
        )
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '(object)'}: {err['msg']}"
            for err in exc.errors()
        )
        raise StructuredOutputError(
            f"the JSON doesn't match {model.__name__}: {problems}"
        ) from exc


def schema_instructions(model: type[BaseModel]) -> str:
    """A prompt fragment asking for a JSON object that matches ``model``."""
    schema = json.dumps(model.model_json_schema(), indent=2)
    return (
        f"Answer with a single JSON object that matches this JSON schema ({model.__name__}). "
        f"Do not add any text outside the JSON.\n\n{schema}"
    )


__all__ = ["StructuredOutputError", "extract_json", "parse_model", "schema_instructions"]
