"""Tests for the benchmark generator, the scoring and the runner."""

import pandas as pd
import pytest
from pydantic import ValidationError

from expagent.agents.critic import IssueCode
from expagent.agents.orchestrator import AgentModels, PipelineConfig
from expagent.eval import (
    DEFAULT_COUNTS,
    EXPECTED_DECISION,
    EXPECTED_PROBLEM,
    BenchmarkCase,
    CaseScore,
    Category,
    System,
    by_category,
    generate_benchmark,
    load_cases,
    markdown_table,
    run_benchmark,
)
from expagent.simulator import Decision, Metric, Unit
from expagent.warehouse import Warehouse


class TestGenerator:
    def test_default_benchmark(self):
        cases = generate_benchmark()
        assert len(cases) == sum(DEFAULT_COUNTS.values()) == 50
        assert len({c.case_id for c in cases}) == 50
        groups = by_category(cases)
        assert {c: len(g) for c, g in groups.items()} == DEFAULT_COUNTS
        for case in cases:
            assert case.expected_decision is EXPECTED_DECISION[case.category]
            assert case.expected_problem == EXPECTED_PROBLEM[case.category]
            assert case.scenario.expected_decision is case.expected_decision
            assert case.scenario.name == case.case_id

    def test_problems_are_critic_codes(self):
        codes = {str(c) for c in IssueCode}
        assert {p for p in EXPECTED_PROBLEM.values() if p} <= codes

    def test_deterministic(self):
        assert generate_benchmark(seed=7) == generate_benchmark(seed=7)
        assert generate_benchmark(seed=7) != generate_benchmark(seed=8)

    def test_category_parameters(self):
        groups = by_category(generate_benchmark())
        for case in groups[Category.CLEAN_WIN]:
            assert 0.04 <= case.true_lift <= 0.07 and case.observed_days is None
        assert {c.scenario.unit for c in groups[Category.CLEAN_WIN]} == {Unit.RIDER, Unit.DRIVER}
        for case in groups[Category.CLEAN_NULL]:
            assert -0.02 <= case.true_lift <= 0.0
        for case in groups[Category.GUARDRAIL_BREACH]:
            assert case.scenario.true_lift(Metric.WAIT_TIME) >= 0.07
        for case in groups[Category.SRM]:
            assert 0.53 <= case.scenario.pathologies.srm.actual_treatment_share <= 0.56
        for case in groups[Category.NOVELTY]:
            assert case.scenario.pathologies.novelty.enabled
            assert case.scenario.marketplace.n_riders == 50_000
        for case in groups[Category.SPILLOVER] + groups[Category.CLEAN_WIN_SUPPLY]:
            assert case.scenario.primary_metric is Metric.RIDE_COMPLETED
            # completed rides inherit the request lift (D-007)
            assert case.true_lift == case.scenario.true_lift(Metric.RIDE_REQUESTED)
        assert all(c.scenario.pathologies.spillover.enabled for c in groups[Category.SPILLOVER])
        for case in groups[Category.EARLY_READ]:
            assert 3 <= case.observed_days <= 5
        for case in groups[Category.UNDERPOWERED]:
            assert case.true_lift == 0.02 and case.scenario.marketplace.n_riders < 4_000

    def test_scale_and_counts(self):
        small = generate_benchmark(counts={Category.CLEAN_WIN: 2}, scale=0.1)
        assert [c.case_id for c in small] == ["clean-win-01", "clean-win-02"]
        assert small[0].scenario.marketplace.n_riders == 2_000
        with pytest.raises(ValueError):
            generate_benchmark(scale=0)

    def test_case_validation(self):
        case = generate_benchmark(counts={Category.EARLY_READ: 1})[0]
        with pytest.raises(ValidationError, match="name must be the case id"):
            BenchmarkCase(**{**case.model_dump(), "case_id": "other"})
        with pytest.raises(ValidationError, match="longer than the experiment"):
            BenchmarkCase(**{**case.model_dump(), "observed_days": 30})


def score(**overrides) -> CaseScore:
    base = dict(
        system="s",
        case_id="c",
        category=Category.SRM,
        expected_decision=Decision.ITERATE,
        decision=Decision.ITERATE,
        true_lift=0.04,
        estimate=0.05,
        ci_lower=0.03,
        ci_upper=0.07,
        expected_problem="SRM",
        flagged=("SRM",),
    )
    return CaseScore(**{**base, **overrides})


class TestCaseScore:
    def test_properties(self):
        s = score()
        assert s.correct and s.abs_error == pytest.approx(0.01) and s.covered and s.detected
        assert s.false_alarms == ()

    def test_misses(self):
        s = score(decision=Decision.SHIP, ci_upper=0.035, flagged=("PEEKING",))
        assert not s.correct and not s.covered and not s.detected
        assert s.false_alarms == ("PEEKING",)

    def test_failed_and_problem_free_runs(self):
        failed = score(decision=None, estimate=None, ci_lower=None, ci_upper=None, flagged=())
        assert not failed.correct and failed.abs_error is None and failed.covered is None
        clean = score(category=Category.CLEAN_WIN, expected_problem=None, flagged=())
        assert clean.detected is None and clean.false_alarms == ()


@pytest.fixture(scope="module")
def report():
    counts = {Category.CLEAN_WIN: 1, Category.SRM: 1, Category.EARLY_READ: 1}
    cases = generate_benchmark(seed=3, counts=counts, scale=0.25)
    systems = [
        System("baseline", PipelineConfig.baseline(), AgentModels.offline),
        System("full", PipelineConfig.full(), AgentModels.offline),
    ]
    with Warehouse() as wh:
        load_cases(wh, cases)
        early = next(c for c in cases if c.category is Category.EARLY_READ)
        days = wh.connection.execute(
            "SELECT MAX(day) + 1 FROM sessions WHERE experiment_id = ?", (early.case_id,)
        ).fetchone()[0]
        assert days == early.observed_days
        with wh.sql_tool() as sql:
            yield run_benchmark(cases, sql, systems)


class TestRunner:
    def test_scores_cover_every_system_and_case(self, report):
        assert len(report.scores) == 2 * 3
        assert [s.system for s in report.scores] == ["baseline"] * 3 + ["full"] * 3
        assert all(s.decision is not None and s.error is None for s in report.scores)
        assert all(s.seconds > 0 and s.model_calls > 0 for s in report.scores)

    def test_the_full_pipeline_flags_srm_and_peeking(self, report):
        full = {s.category: s for s in report.scores if s.system == "full"}
        assert full[Category.SRM].detected and full[Category.SRM].correct
        assert full[Category.EARLY_READ].detected and full[Category.EARLY_READ].correct
        assert full[Category.CLEAN_WIN].flagged == ()
        baseline = {s.category: s for s in report.scores if s.system == "baseline"}
        assert not baseline[Category.SRM].detected

    def test_summary_matches_the_scores(self, report):
        summary = report.summary().set_index("system")
        for system in ("baseline", "full"):
            mine = [s for s in report.scores if s.system == system]
            accuracy = sum(s.correct for s in mine) / len(mine)
            assert summary.loc[system, "decision_accuracy"] == pytest.approx(accuracy)
            problems = [s for s in mine if s.expected_problem]
            recall = sum(bool(s.detected) for s in problems) / len(problems)
            assert summary.loc[system, "detection_recall"] == pytest.approx(recall)
            errors = [s.abs_error for s in mine]
            assert summary.loc[system, "effect_mae"] == pytest.approx(sum(errors) / len(errors))
        assert summary.loc["full", "mean_revisions"] > summary.loc["baseline", "mean_revisions"]

    def test_tables(self, report):
        by_cat = report.accuracy_by_category()
        assert list(by_cat.columns) == ["baseline", "full"]
        assert list(by_cat.index) == ["clean_win", "srm", "early_read"]
        assert list(report.detection_by_problem().index) == ["SRM", "PEEKING"]
        effects = report.effect_error_by_category()
        assert {"effect_mae", "ci_coverage"} <= set(effects.columns)
        assert len(report.scores_frame()) == 6


def test_markdown_table():
    frame = pd.DataFrame({"system": ["a", "b"], "accuracy": [0.5, 0.25], "n": [2, 4]})
    text = markdown_table(frame, percent=["accuracy"])
    assert text.splitlines() == [
        "| system | accuracy | n |",
        "|---|---|---|",
        "| a | 50% | 2 |",
        "| b | 25% | 4 |",
    ]
    indexed = pd.DataFrame({"x": [1.23456, float("nan")]}, index=pd.Index(["r1", "r2"], name="k"))
    assert markdown_table(indexed).splitlines()[2:] == ["| r1 | 1.23 |", "| r2 | – |"]
