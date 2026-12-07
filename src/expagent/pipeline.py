"""One-call helpers: simulate a scenario, load it, and run the agents on it.

The CLI, the Streamlit demo and the notebooks all need the same three steps, so they
live here: :func:`load_scenario_into` simulates a scenario (with a pre-period for rider
and driver designs) into a warehouse, :func:`make_models` builds the agents' model
clients (offline policies, or a real provider through the optional adapters), and
:func:`run_scenario` does everything and returns the
:class:`~expagent.agents.orchestrator.RunResult`.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from expagent.agents.adapters import AnthropicClient, OpenAIClient
from expagent.agents.handoff import Question
from expagent.agents.orchestrator import AgentModels, Orchestrator, PipelineConfig, RunResult
from expagent.simulator import ExperimentScenario, Unit, simulate, simulate_pre_period
from expagent.warehouse import Warehouse

PRE_PERIOD_DAYS = 14


class Provider(StrEnum):
    """Where the agents' model comes from."""

    OFFLINE = "offline"
    OFFLINE_THOROUGH = "offline-thorough"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


PIPELINES = {
    "full": PipelineConfig.full,
    "no_critic": PipelineConfig.no_critic,
    "baseline": PipelineConfig.baseline,
}
"""Pipeline configurations by name."""


def make_models(
    provider: Provider | str = Provider.OFFLINE, model: str | None = None
) -> AgentModels:
    """Model clients for every agent.

    ``offline`` and ``offline-thorough`` use the deterministic policies (no network).
    ``anthropic`` and ``openai`` use one real model for every agent and need the
    ``llm`` extra, an API key in the environment, and ``model``.

    Raises:
        ValueError: if a real provider is chosen without a model name.
    """
    provider = Provider(provider)
    if provider is Provider.OFFLINE:
        return AgentModels.offline()
    if provider is Provider.OFFLINE_THOROUGH:
        return AgentModels.offline(thorough_analyst=True)
    if not model:
        raise ValueError(f"the {provider} provider needs a model name")
    client = AnthropicClient(model) if provider is Provider.ANTHROPIC else OpenAIClient(model)
    return AgentModels.single(client)


def load_scenario_into(
    warehouse: Warehouse,
    scenario: ExperimentScenario,
    *,
    observed_days: int | None = None,
    pre_period_days: int = PRE_PERIOD_DAYS,
) -> str:
    """Simulate ``scenario`` (and its pre-period) into ``warehouse``; returns its id."""
    pre = None
    if scenario.unit is not Unit.CITY_DAY and pre_period_days > 0:
        pre = simulate_pre_period(scenario, pre_period_days)
    return warehouse.load(simulate(scenario), pre_period=pre, observed_days=observed_days)


def run_scenario(
    scenario: ExperimentScenario,
    *,
    pipeline: PipelineConfig | str = "full",
    models: AgentModels | None = None,
    question: str | None = None,
    observed_days: int | None = None,
    database: str | Path | None = None,
) -> RunResult:
    """Simulate ``scenario`` and run the agents on it.

    Args:
        scenario: The experiment to simulate.
        pipeline: A configuration or its name (``full``, ``no_critic``, ``baseline``).
        models: The agents' model clients; offline policies if omitted.
        question: The question to ask; built from the hypothesis if omitted.
        observed_days: Ask after this many days of data (an interim read).
        database: Keep the warehouse in this SQLite file instead of in memory.
    """
    config = PIPELINES[pipeline]() if isinstance(pipeline, str) else pipeline
    models = models if models is not None else AgentModels.offline()
    text = question or f"Should we ship this? {scenario.hypothesis}"
    with Warehouse(database) as warehouse:
        experiment_id = load_scenario_into(warehouse, scenario, observed_days=observed_days)
        with warehouse.sql_tool() as sql:
            orchestrator = Orchestrator(models, sql, config=config)
            return orchestrator.run(Question(text=text, experiment_id=experiment_id))


__all__ = [
    "PIPELINES",
    "PRE_PERIOD_DAYS",
    "Provider",
    "load_scenario_into",
    "make_models",
    "run_scenario",
]
