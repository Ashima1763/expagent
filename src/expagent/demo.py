"""Helpers behind the Streamlit demo (``app/streamlit_app.py``).

The demo itself is a thin UI; everything it computes is here so it can be tested
without Streamlit: building a scenario from a few controls, finding the example
scenarios, and turning a run into tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from expagent.agents.orchestrator import RunResult
from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    SpilloverConfig,
    SRMConfig,
    TreatmentEffect,
    Unit,
    load_scenario,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "scenarios" / "examples"
"""The example scenarios, when running from a checkout of the repository."""


def example_scenarios(directory: str | Path = EXAMPLES_DIR) -> dict[str, ExperimentScenario]:
    """Example scenarios by name (empty if the directory doesn't exist)."""
    folder = Path(directory)
    if not folder.is_dir():
        return {}
    return {
        scenario.name: scenario
        for scenario in (load_scenario(p) for p in sorted(folder.glob("*.yaml")))
    }


def custom_scenario(
    *,
    lift: float,
    primary_metric: Metric | str = Metric.RIDE_REQUESTED,
    unit: Unit | str = Unit.RIDER,
    n_riders: int = 20_000,
    wait_time_lift: float = 0.0,
    srm_share: float | None = None,
    novelty_multiplier: float | None = None,
    spillover: float | None = None,
    seed: int = 1,
) -> ExperimentScenario:
    """A scenario from the demo's controls.

    Args:
        lift: True relative lift in ride requests (completed rides inherit it).
        primary_metric: The decision metric.
        unit: Randomization unit.
        n_riders: Market size (drivers are a tenth of it).
        wait_time_lift: True relative change in wait time (a guardrail).
        srm_share: Buggy treatment share, to inject SRM.
        novelty_multiplier: Day-0 lift multiplier (two-day half-life), to inject novelty.
        spillover: Control contamination in [0, 1], to inject spillover.
        seed: Random seed.
    """
    effects = [TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=lift)]
    if wait_time_lift:
        effects.append(TreatmentEffect(metric=Metric.WAIT_TIME, relative_lift=wait_time_lift))
    pathologies = Pathologies(
        srm=SRMConfig(enabled=srm_share is not None, actual_treatment_share=srm_share or 0.5),
        novelty=NoveltyConfig(
            enabled=novelty_multiplier is not None,
            initial_multiplier=novelty_multiplier or 1.0,
            half_life_days=2.0,
        ),
        spillover=SpilloverConfig(
            enabled=spillover is not None, control_contamination=spillover or 0.0
        ),
    )
    primary = Metric(primary_metric)
    return ExperimentScenario(
        name="demo",
        hypothesis=f"The change increases {primary.value.replace('_', ' ')} per session.",
        unit=Unit(unit),
        primary_metric=primary,
        guardrail_metrics=(Metric.WAIT_TIME,) if primary is not Metric.WAIT_TIME else (),
        effects=tuple(effects),
        pathologies=pathologies,
        marketplace=MarketplaceConfig(n_riders=n_riders, n_drivers=max(n_riders // 10, 20)),
        seed=seed,
    )


def critique_frame(result: RunResult) -> pd.DataFrame:
    """Every issue from every review round."""
    rows = [
        {
            "round": critique.round,
            "code": str(issue.code),
            "severity": str(issue.severity),
            "resolved": issue.resolved,
            "message": issue.message,
        }
        for critique in result.critiques
        for issue in critique.issues
    ]
    return pd.DataFrame(rows, columns=["round", "code", "severity", "resolved", "message"])


def trace_frame(result: RunResult) -> pd.DataFrame:
    """The run's trace: one row per model call, tool call or hand-off."""
    if result.trace is None:
        return pd.DataFrame(columns=["index", "agent", "kind", "summary"])
    records = [
        {"index": e.index, "agent": e.agent, "kind": str(e.kind), "summary": e.summary}
        for e in result.trace
    ]
    return pd.DataFrame(records, columns=["index", "agent", "kind", "summary"])


__all__ = [
    "EXAMPLES_DIR",
    "critique_frame",
    "custom_scenario",
    "example_scenarios",
    "trace_frame",
]
