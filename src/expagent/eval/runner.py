"""Running systems over the benchmark.

:func:`load_cases` simulates every case and loads it into one warehouse (with a 14-day
pre-period for rider and driver designs, and only the observed days for early reads).
:func:`run_benchmark` then runs each :class:`System` on every case through the
orchestrator and scores it, and :class:`BenchmarkReport` turns the scores into tables.

A system is a pipeline configuration plus the model behind each agent. The default
systems use the offline policies (D-031): they measure what the pipeline's structure
and checks add for a fixed, careless analyst, not the judgement of a language model.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from expagent.agents.handoff import Question
from expagent.agents.orchestrator import AgentModels, Orchestrator, PipelineConfig
from expagent.eval.benchmark import BenchmarkCase
from expagent.eval.scoring import (
    CaseScore,
    accuracy_by_category,
    detection_by_problem,
    effect_error_by_category,
    score_case,
    scores_frame,
    summarise,
)
from expagent.simulator import Unit, simulate, simulate_pre_period
from expagent.warehouse import MetricCatalog, ReadOnlySQLTool, Warehouse

PRE_PERIOD_DAYS = 14


@dataclass(frozen=True)
class System:
    """Something to benchmark: a pipeline configuration and its models.

    Attributes:
        name: Label in the results.
        config: Which stages run.
        models: Builds the agents' model clients (called once per case, so stateful
            clients start fresh).
        description: One line for the results tables.
    """

    name: str
    config: PipelineConfig
    models: Callable[[], AgentModels]
    description: str = ""


def default_systems() -> list[System]:
    """The ablation: the same careless analyst policy alone, in the pipeline without a
    Critic, and in the full pipeline; plus a careful single analyst for reference."""
    return [
        System(
            "baseline",
            PipelineConfig.baseline(),
            AgentModels.offline,
            "Analyst alone (naive policy)",
        ),
        System(
            "no_critic",
            PipelineConfig.no_critic(),
            AgentModels.offline,
            "Planner, Data, Analyst (naive policy), Reporter",
        ),
        System(
            "full",
            PipelineConfig.full(),
            AgentModels.offline,
            "Planner, Data, Analyst (naive policy) and Critic, Reporter",
        ),
        System(
            "baseline_thorough",
            PipelineConfig.baseline(),
            lambda: AgentModels.offline(thorough_analyst=True),
            "Analyst alone (thorough policy: SRM, daily lift, interim checks)",
        ),
    ]


def load_cases(
    warehouse: Warehouse, cases: Sequence[BenchmarkCase], *, pre_period_days: int = PRE_PERIOD_DAYS
) -> None:
    """Simulate every case and load it under its case id."""
    for case in cases:
        result = simulate(case.scenario)
        pre = None
        if case.scenario.unit is not Unit.CITY_DAY:
            pre = simulate_pre_period(case.scenario, pre_period_days)
        warehouse.load(result, pre_period=pre, observed_days=case.observed_days)


def build_benchmark_warehouse(
    cases: Sequence[BenchmarkCase], path: str | Path | None = None
) -> Warehouse:
    """A new warehouse (in memory, or a file at ``path``) holding every case."""
    warehouse = Warehouse(path)
    load_cases(warehouse, cases)
    return warehouse


def run_system(
    system: System,
    cases: Sequence[BenchmarkCase],
    sql: ReadOnlySQLTool,
    catalog: MetricCatalog | None = None,
) -> list[CaseScore]:
    """Run one system on every case and score it."""
    scores = []
    for case in cases:
        orchestrator = Orchestrator(system.models(), sql, catalog, config=system.config)
        start = time.perf_counter()
        result = orchestrator.run(Question(text=case.question, experiment_id=case.case_id))
        seconds = time.perf_counter() - start
        scores.append(score_case(case, result, system=system.name, seconds=seconds))
    return scores


@dataclass(frozen=True)
class BenchmarkReport:
    """Scores of several systems on the same cases, with summary tables."""

    cases: tuple[BenchmarkCase, ...]
    systems: tuple[System, ...]
    scores: tuple[CaseScore, ...]

    def summary(self) -> pd.DataFrame:
        """Headline measures per system."""
        return summarise(self.scores)

    def accuracy_by_category(self) -> pd.DataFrame:
        """Decision accuracy per category and system."""
        return accuracy_by_category(self.scores)

    def detection_by_problem(self) -> pd.DataFrame:
        """Detection recall per problem and system."""
        return detection_by_problem(self.scores)

    def effect_error_by_category(self) -> pd.DataFrame:
        """Effect error and coverage per category."""
        return effect_error_by_category(self.scores)

    def scores_frame(self) -> pd.DataFrame:
        """Every score, one row per system and case."""
        return scores_frame(self.scores)


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    sql: ReadOnlySQLTool,
    systems: Sequence[System] | None = None,
    catalog: MetricCatalog | None = None,
) -> BenchmarkReport:
    """Run every system on every case (already loaded in ``sql``'s warehouse)."""
    systems = list(systems) if systems is not None else default_systems()
    scores: list[CaseScore] = []
    for system in systems:
        scores += run_system(system, cases, sql, catalog)
    return BenchmarkReport(tuple(cases), tuple(systems), tuple(scores))


def markdown_table(
    frame: pd.DataFrame,
    *,
    percent: Sequence[str] = (),
    digits: int = 3,
    percent_digits: int = 0,
) -> str:
    """A GitHub Markdown table, formatting ``percent`` columns as percentages.

    Written here so the core package doesn't need ``tabulate``.
    """
    frame = frame.reset_index() if frame.index.name or frame.index.names[0] else frame
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    lines = [header, rule]
    for _, row in frame.iterrows():
        cells = []
        for column, value in row.items():
            if isinstance(value, float):
                if pd.isna(value):
                    cells.append("–")
                elif column in percent:
                    cells.append(f"{value:.{percent_digits}%}")
                else:
                    cells.append(f"{value:.{digits}g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


__all__ = [
    "PRE_PERIOD_DAYS",
    "BenchmarkReport",
    "System",
    "build_benchmark_warehouse",
    "default_systems",
    "load_cases",
    "markdown_table",
    "run_benchmark",
    "run_system",
]
