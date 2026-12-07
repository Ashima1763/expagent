"""Agent core: typed messages, a provider-agnostic LLM interface, tools and the loop.

* :mod:`~expagent.agents.messages`: the conversation between an agent and its model
  (:class:`Message`, :class:`ToolCall`, :class:`LLMRequest`, :class:`LLMResponse`).
* :class:`LLMClient`: the interface every model client implements, with
  :class:`ScriptedLLM` for deterministic tests and the Anthropic and OpenAI adapters in
  :mod:`~expagent.agents.adapters` (optional ``llm`` extra).
* :class:`ToolRegistry`: typed tools whose argument models are the JSON schema the
  model sees; :func:`warehouse_toolkit` wraps the SQL tool and the stats toolkit.
* :func:`run_tool_loop`: ask the model, run its tool calls, repeat until it is done.
* :class:`Handoff` and :class:`Trace`: typed messages between agents and a record of
  every step.

The agents live in their own modules: :mod:`~expagent.agents.planner`,
:mod:`~expagent.agents.data`, :mod:`~expagent.agents.analyst`,
:mod:`~expagent.agents.critic` and :mod:`~expagent.agents.reporter`, run together by
:class:`~expagent.agents.orchestrator.Orchestrator`. :mod:`~expagent.agents.policies`
holds deterministic stand-ins for a model, for tests and offline runs.
"""

from expagent.agents.handoff import AgentName, Handoff, Question
from expagent.agents.llm import LLMClient, LLMError
from expagent.agents.loop import LoopResult, LoopStop, run_tool_loop
from expagent.agents.messages import (
    LLMRequest,
    LLMResponse,
    Message,
    Role,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
    check_tool_pairing,
)
from expagent.agents.scripted import (
    ScriptedLLM,
    ScriptExhaustedError,
    estimate_tokens,
    last_tool_results,
    reply,
    tool_use,
)
from expagent.agents.structured import (
    StructuredOutputError,
    extract_json,
    parse_model,
    schema_instructions,
)
from expagent.agents.toolkit import warehouse_toolkit
from expagent.agents.tools import Tool, ToolOutcome, ToolRegistry, render_output
from expagent.agents.trace import EventKind, Trace, TraceEvent

__all__ = [
    "AgentName",
    "EventKind",
    "Handoff",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "LoopResult",
    "LoopStop",
    "Message",
    "Question",
    "Role",
    "ScriptExhaustedError",
    "ScriptedLLM",
    "StopReason",
    "StructuredOutputError",
    "Tool",
    "ToolCall",
    "ToolOutcome",
    "ToolRegistry",
    "ToolSpec",
    "Trace",
    "TraceEvent",
    "Usage",
    "check_tool_pairing",
    "estimate_tokens",
    "extract_json",
    "last_tool_results",
    "parse_model",
    "render_output",
    "reply",
    "run_tool_loop",
    "schema_instructions",
    "tool_use",
    "warehouse_toolkit",
]
