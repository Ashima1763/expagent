"""Provider adapters for the :class:`~expagent.agents.llm.LLMClient` interface.

Importing this package never imports a provider SDK; each client imports its SDK only
when it has to build its own connection (install with ``pip install "expagent[llm]"``).
"""

from expagent.agents.adapters.anthropic_client import (
    AnthropicClient,
    from_anthropic_response,
    to_anthropic_kwargs,
    to_anthropic_messages,
)
from expagent.agents.adapters.openai_client import (
    ERROR_PREFIX,
    OpenAIClient,
    from_openai_response,
    to_openai_kwargs,
    to_openai_messages,
)

__all__ = [
    "ERROR_PREFIX",
    "AnthropicClient",
    "OpenAIClient",
    "from_anthropic_response",
    "from_openai_response",
    "to_anthropic_kwargs",
    "to_anthropic_messages",
    "to_openai_kwargs",
    "to_openai_messages",
]
