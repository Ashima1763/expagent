"""Helpers shared by the provider adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def get_field(obj: Any, name: str, default: Any = None) -> Any:
    """``obj[name]`` for mappings, ``obj.name`` otherwise; ``default`` if missing or None.

    SDK responses are typed objects, but recorded or mocked responses are often plain
    dicts, so the adapters read both the same way.
    """
    if obj is None:
        return default
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    return default if value is None else value
