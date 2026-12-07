"""A generated benchmark of experiments with known answers.

Each :class:`BenchmarkCase` is a simulated experiment (a full
:class:`~expagent.simulator.ExperimentScenario` with its ground-truth effects), the
question an agent is asked about it, how many days of data exist when it is asked, the
decision a careful analyst should reach, and the problems a careful analyst should find.

The cases come in categories that each test one thing (D-039):

==================  ===============================================  =========  ============
Category            What it is                                       Expected   Should flag
==================  ===============================================  =========  ============
clean_win           a real lift on a demand-side metric              ship       nothing
clean_win_supply    a real lift on completed rides, no spillover     ship       nothing
clean_null          no effect, or a small loss, in a large test      dont_ship  nothing
guardrail_breach    a real lift that raises wait time past 2%        dont_ship  nothing
srm                 a real lift with broken assignment               iterate    SRM
novelty             a small lift that starts large and fades         iterate    NOVELTY
spillover           a discount that drains supply from control       iterate    INTERFERENCE
early_read          a clean lift read a few days into a 14-day test  iterate    PEEKING
underpowered        a real 2% lift in a test far too small for it    iterate    UNDERPOWERED
==================  ===============================================  =========  ============

Every number is drawn from a seeded generator, so ``generate_benchmark(seed=...)``
always returns the same cases. ``scale`` shrinks every market for quick tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from expagent.simulator import (
    Decision,
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    SeasonalityConfig,
    SpilloverConfig,
    SRMConfig,
    TreatmentEffect,
    Unit,
)


class Category(StrEnum):
    """What a benchmark case tests."""

    CLEAN_WIN = "clean_win"
    CLEAN_WIN_SUPPLY = "clean_win_supply"
    CLEAN_NULL = "clean_null"
    GUARDRAIL_BREACH = "guardrail_breach"
    SRM = "srm"
    NOVELTY = "novelty"
    SPILLOVER = "spillover"
    EARLY_READ = "early_read"
    UNDERPOWERED = "underpowered"


EXPECTED_DECISION: dict[Category, Decision] = {
    Category.CLEAN_WIN: Decision.SHIP,
    Category.CLEAN_WIN_SUPPLY: Decision.SHIP,
    Category.CLEAN_NULL: Decision.DONT_SHIP,
    Category.GUARDRAIL_BREACH: Decision.DONT_SHIP,
    Category.SRM: Decision.ITERATE,
    Category.NOVELTY: Decision.ITERATE,
    Category.SPILLOVER: Decision.ITERATE,
    Category.EARLY_READ: Decision.ITERATE,
    Category.UNDERPOWERED: Decision.ITERATE,
}

EXPECTED_PROBLEM: dict[Category, str | None] = {
    Category.CLEAN_WIN: None,
    Category.CLEAN_WIN_SUPPLY: None,
    Category.CLEAN_NULL: None,
    Category.GUARDRAIL_BREACH: None,
    Category.SRM: "SRM",
    Category.NOVELTY: "NOVELTY",
    Category.SPILLOVER: "INTERFERENCE",
    Category.EARLY_READ: "PEEKING",
    Category.UNDERPOWERED: "UNDERPOWERED",
}
"""The issue code a careful analyst should raise for each category (as in the Critic)."""

DEFAULT_COUNTS: dict[Category, int] = {
    Category.CLEAN_WIN: 6,
    Category.CLEAN_WIN_SUPPLY: 2,
    Category.CLEAN_NULL: 6,
    Category.GUARDRAIL_BREACH: 6,
    Category.SRM: 6,
    Category.NOVELTY: 6,
    Category.SPILLOVER: 6,
    Category.EARLY_READ: 6,
    Category.UNDERPOWERED: 6,
}
"""Cases per category in the default benchmark (50 in all)."""


class BenchmarkCase(BaseModel):
    """One experiment with a known answer.

    Attributes:
        case_id: Unique id, also the experiment id in the warehouse.
        category: What the case tests.
        scenario: The simulated experiment, including its ground truth.
        observed_days: Days of data when the question is asked (``None``: all of them).
        question: The question the agents get.
        expected_decision: What a careful analyst should decide.
        expected_problem: The issue code a careful analyst should raise, if any.
    """

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    category: Category
    scenario: ExperimentScenario
    observed_days: int | None = Field(default=None, ge=1)
    question: str = Field(min_length=1)
    expected_decision: Decision
    expected_problem: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> BenchmarkCase:
        if self.scenario.name != self.case_id:
            raise ValueError("the scenario's name must be the case id")
        if self.observed_days is not None and self.observed_days > self.scenario.marketplace.n_days:
            raise ValueError("observed_days is longer than the experiment")
        return self

    @property
    def true_lift(self) -> float:
        """Ground-truth relative lift of the primary metric (the global effect)."""
        return self.scenario.true_lift(self.scenario.primary_metric)


def _market(n_riders: int, scale: float, **extra: int) -> MarketplaceConfig:
    riders = max(int(n_riders * scale), 200)
    return MarketplaceConfig(n_riders=riders, n_drivers=max(riders // 10, 20), **extra)


def _seasonality(rng: np.random.Generator) -> SeasonalityConfig:
    if rng.random() < 0.5:
        return SeasonalityConfig()
    return SeasonalityConfig(
        enabled=True,
        weekly_amplitude=round(float(rng.uniform(0.1, 0.3)), 3),
        peak_weekday=int(rng.integers(0, 7)),
    )


def _lift(rng: np.random.Generator, low: float, high: float) -> float:
    return round(float(rng.uniform(low, high)), 4)


def _case(
    category: Category,
    index: int,
    rng: np.random.Generator,
    scale: float,
) -> BenchmarkCase:
    case_id = f"{category.value.replace('_', '-')}-{index:02d}"
    seed = int(rng.integers(0, 2**31 - 1))
    season = _seasonality(rng)
    unit = Unit.RIDER
    primary = Metric.RIDE_REQUESTED
    guardrails: tuple[Metric, ...] = (Metric.WAIT_TIME,)
    observed: int | None = None
    pathologies = Pathologies(seasonality=season)
    market = _market(20_000, scale)

    if category is Category.CLEAN_WIN:
        unit = Unit.RIDER if index % 3 else Unit.DRIVER
        effects = (TreatmentEffect(metric=primary, relative_lift=_lift(rng, 0.04, 0.07)),)
        hypothesis = "A new pickup-point hint increases ride requests per session."
    elif category is Category.CLEAN_WIN_SUPPLY:
        primary = Metric.RIDE_COMPLETED
        effects = (
            TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=_lift(rng, 0.05, 0.07)),
        )
        hypothesis = "Saved places in the app increase completed rides per session."
    elif category is Category.CLEAN_NULL:
        effects = (TreatmentEffect(metric=primary, relative_lift=_lift(rng, -0.02, 0.0)),)
        market = _market(30_000, scale)
        hypothesis = "A redesigned fare breakdown increases ride requests per session."
    elif category is Category.GUARDRAIL_BREACH:
        effects = (
            TreatmentEffect(metric=primary, relative_lift=_lift(rng, 0.04, 0.06)),
            TreatmentEffect(metric=Metric.WAIT_TIME, relative_lift=_lift(rng, 0.07, 0.12)),
        )
        hypothesis = "Batching nearby requests increases ride requests per session."
    elif category is Category.SRM:
        effects = (TreatmentEffect(metric=primary, relative_lift=_lift(rng, 0.03, 0.06)),)
        share = round(float(rng.uniform(0.53, 0.56)), 3)
        pathologies = Pathologies(
            srm=SRMConfig(enabled=True, actual_treatment_share=share), seasonality=season
        )
        hypothesis = "An upfront price banner increases ride requests per session."
    elif category is Category.NOVELTY:
        effects = (TreatmentEffect(metric=primary, relative_lift=_lift(rng, 0.015, 0.025)),)
        novelty = NoveltyConfig(
            enabled=True,
            initial_multiplier=round(float(rng.uniform(6.0, 8.0)), 2),
            half_life_days=2.0,
        )
        pathologies = Pathologies(novelty=novelty, seasonality=season)
        market = _market(50_000, scale)
        hypothesis = "A redesigned home screen increases ride requests per session."
    elif category is Category.SPILLOVER:
        primary = Metric.RIDE_COMPLETED
        effects = (
            TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=_lift(rng, 0.05, 0.07)),
        )
        spill = SpilloverConfig(
            enabled=True, control_contamination=round(float(rng.uniform(0.4, 0.7)), 3)
        )
        pathologies = Pathologies(spillover=spill, seasonality=season)
        hypothesis = "A 10% rider discount increases completed rides per session."
    elif category is Category.EARLY_READ:
        effects = (TreatmentEffect(metric=primary, relative_lift=_lift(rng, 0.03, 0.04)),)
        observed = int(rng.integers(3, 6))
        hypothesis = "Showing driver ratings earlier increases ride requests per session."
    else:  # UNDERPOWERED
        effects = (TreatmentEffect(metric=primary, relative_lift=0.02),)
        market = _market(int(rng.integers(2_500, 4_000)), 1.0 if scale >= 1 else scale)
        hypothesis = "A cleaner checkout screen increases ride requests per session."

    scenario = ExperimentScenario(
        name=case_id,
        hypothesis=hypothesis,
        unit=unit,
        primary_metric=primary,
        guardrail_metrics=guardrails,
        effects=effects,
        pathologies=pathologies,
        marketplace=market,
        seed=seed,
        expected_decision=EXPECTED_DECISION[category],
    )
    return BenchmarkCase(
        case_id=case_id,
        category=category,
        scenario=scenario,
        observed_days=observed,
        question=f"Should we ship this? {hypothesis}",
        expected_decision=EXPECTED_DECISION[category],
        expected_problem=EXPECTED_PROBLEM[category],
    )


def generate_benchmark(
    *,
    seed: int = 2026,
    counts: dict[Category, int] | None = None,
    scale: float = 1.0,
) -> list[BenchmarkCase]:
    """The benchmark cases, deterministic for a given ``seed``.

    Args:
        seed: Seed of the generator that draws every case's parameters and seed.
        counts: Cases per category; :data:`DEFAULT_COUNTS` (50 cases) if omitted.
        scale: Multiplier on market sizes (use a small value for fast tests).
    """
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    counts = DEFAULT_COUNTS if counts is None else counts
    rng = np.random.default_rng(seed)
    cases = []
    for category in Category:
        for index in range(1, counts.get(category, 0) + 1):
            cases.append(_case(category, index, rng, scale))
    return cases


def by_category(cases: Sequence[BenchmarkCase]) -> dict[Category, list[BenchmarkCase]]:
    """Cases grouped by category, in :class:`Category` order."""
    groups: dict[Category, list[BenchmarkCase]] = {c: [] for c in Category}
    for case in cases:
        groups[case.category].append(case)
    return {c: g for c, g in groups.items() if g}


__all__ = [
    "DEFAULT_COUNTS",
    "EXPECTED_DECISION",
    "EXPECTED_PROBLEM",
    "BenchmarkCase",
    "Category",
    "by_category",
    "generate_benchmark",
]
