"""The provider-agnostic LLM interface every agent calls (D-005).

An agent never imports a provider SDK. It builds an
:class:`~expagent.agents.messages.LLMRequest` and passes it to an :class:`LLMClient`:

* :class:`~expagent.agents.scripted.ScriptedLLM` for tests and offline runs (no network,
  fully deterministic);
* :class:`~expagent.agents.adapters.AnthropicClient` and
  :class:`~expagent.agents.adapters.OpenAIClient`, available with the ``llm`` extra
  (``pip install "expagent[llm]"``).

Anything with a matching ``complete`` method is a client, so a caching or logging
wrapper is just another class.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from expagent.agents.messages import LLMRequest, LLMResponse


class LLMError(RuntimeError):
    """A client couldn't produce a valid :class:`LLMResponse`."""


@runtime_checkable
class LLMClient(Protocol):
    """Anything that turns an :class:`LLMRequest` into an :class:`LLMResponse`."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one model call."""
        ...


__all__ = ["LLMClient", "LLMError"]
