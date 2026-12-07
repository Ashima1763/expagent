"""Tests for the Planner and Data agents and their offline policies."""

import json
from pathlib import Path

import pytest

from expagent.agents import Question, ScriptedLLM, tool_use
from expagent.agents.data import DataAgent, DataAgentError
from expagent.agents.planner import (
    DEFAULT_MDE,
    PlannerAgent,
    PlannerError,
    interference_risk,
)
from expagent.agents.policies import (
    DataPolicy,
    PlannerPolicy,
    best_matching_experiment,
    mde_from_text,
)
from expagent.simulator import Unit, load_scenario, simulate, simulate_pre_period
from expagent.warehouse import (
    VarianceSource,
    Warehouse,
    default_catalog,
    fetch_design,
    plan_power,
)

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"
CATALOG = default_catalog()


@pytest.fixture(scope="module")
def examples():
    """The example experiments with pre-periods, plus a 5-day snapshot and a
    city-day copy of the clean example."""
    with Warehouse() as wh:
        for path in sorted(EXAMPLES.glob("*.yaml")):
            scenario = load_scenario(path)
            wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario, 14))
        clean = load_scenario(EXAMPLES / "referral_reward_clean.yaml")
        wh.load(simulate(clean), experiment_id="referral-day5", observed_days=5)
        switchback = clean.model_copy(update={"unit": Unit.CITY_DAY, "name": "referral-sb"})
        wh.load(simulate(switchback))
        with wh.sql_tool() as sql:
            yield wh, sql


def plan(sql, text, experiment_id=None):
    return PlannerAgent(PlannerPolicy(), sql).run(Question(text=text, experiment_id=experiment_id))


class TestPolicyHelpers:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Did it work?", DEFAULT_MDE),
            ("We need an MDE of 2% on requests", 0.02),
            ("Can we detect a 1.5% lift?", 0.015),
            ("minimum detectable effect: 4 %", 0.04),
            ("Revenue grew 10% last year", DEFAULT_MDE),
        ],
    )
    def test_mde_from_text(self, text, expected):
        assert mde_from_text(text, DEFAULT_MDE) == pytest.approx(expected)

    def test_best_matching_experiment(self):
        listing = (
            "experiment_id | hypothesis\n"
            "referral_reward_clean | Raising the referral reward increases requests.\n"
            "surge_banner_srm | Showing an upfront surge banner increases completed rides.\n"
            "(2 rows)"
        )
        assert best_matching_experiment("Did the surge banner work?", listing) == (
            "surge_banner_srm"
        )
        assert best_matching_experiment("referral reward?", listing) == "referral_reward_clean"
        assert best_matching_experiment("weather", listing) is None


class TestPlanner:
    def test_plan_for_a_named_experiment(self, examples):
        _, sql = examples
        spec = plan(sql, "Should we ship it? MDE of 2%", "referral_reward_clean")
        assert spec.experiment_id == "referral_reward_clean" and spec.relative_mde == 0.02
        assert spec.design == fetch_design(sql, "referral_reward_clean")
        expected = plan_power(
            sql, CATALOG.get("ride_requested"), "referral_reward_clean", relative_mde=0.02
        )
        assert spec.power_plan == expected
        assert spec.power_plan.variance_source is VarianceSource.PRE_PERIOD
        assert spec.interference_risk is None and not spec.interim and spec.through_day is None
        assert not spec.filled_in

    def test_finds_the_experiment_from_the_question(self, examples):
        _, sql = examples
        spec = plan(sql, "Did the upfront surge banner increase completed rides?")
        assert spec.experiment_id == "surge_banner_srm"
        assert spec.relative_mde == DEFAULT_MDE

    def test_interference_risk(self, examples):
        _, sql = examples
        spill = plan(sql, "Ship the discount?", "rider_discount_spillover")
        assert "shared-supply primary metric (ride_completed)" in spill.interference_risk
        assert "switchback" in spill.summary()
        # A city-day design isn't exposed, whatever its metric.
        design = fetch_design(sql, "referral-sb").model_copy(
            update={"primary_metric": "ride_completed"}
        )
        assert interference_risk(design, CATALOG) is None

    def test_interim_snapshot(self, examples):
        _, sql = examples
        spec = plan(sql, "Early read?", "referral-day5")
        assert spec.interim and spec.through_day == 4
        req = spec.analysis_request()
        assert req.through_day == 4 and req.question == "Early read?"

    def test_city_day_plans_from_the_control_arm(self, examples):
        _, sql = examples
        spec = plan(sql, "Switchback read", "referral-sb")
        assert spec.power_plan.variance_source is VarianceSource.CONTROL_ARM

    def test_missing_or_stale_power_plan_is_filled_in(self, examples):
        _, sql = examples
        exp = "referral_reward_clean"
        skipped = ScriptedLLM([json.dumps({"experiment_id": exp, "relative_mde": 0.05})])
        spec = PlannerAgent(skipped, sql).run(Question(text="q", experiment_id=exp))
        assert spec.filled_in == ("power_plan",) and spec.power_plan.relative_mde == 0.05

        args = {"experiment_id": exp, "metric": "ride_requested", "relative_mde": 0.1}
        other_mde = ScriptedLLM(
            [
                tool_use(("power_plan", args)),
                json.dumps({"experiment_id": exp, "relative_mde": 0.02}),
            ]
        )
        spec = PlannerAgent(other_mde, sql).run(Question(text="q", experiment_id=exp))
        assert spec.filled_in == ("power_plan",) and spec.power_plan.relative_mde == 0.02

    def test_refuses_a_plan_for_another_experiment(self, examples):
        _, sql = examples
        wrong = ScriptedLLM([json.dumps({"experiment_id": "surge_banner_srm"})])
        with pytest.raises(PlannerError, match="the question is about"):
            PlannerAgent(wrong, sql).run(Question(text="q", experiment_id="referral_reward_clean"))

    def test_unknown_experiment(self, examples):
        _, sql = examples
        with pytest.raises(PlannerError, match="no experiment 'nope'"):
            PlannerAgent(ScriptedLLM([json.dumps({"experiment_id": "nope"})]), sql).run(
                Question(text="q")
            )
        with pytest.raises(PlannerError, match="'unknown'"):
            plan(sql, "What about the weather?")


class TestDataAgent:
    def test_clean_experiment_is_ready(self, examples):
        _, sql = examples
        spec = plan(sql, "q", "referral_reward_clean")
        dataset = DataAgent(DataPolicy(), sql).run(spec)
        assert dataset.ready and dataset.report.passed and not dataset.filled_in
        assert dataset.analysis_rows == ("control", "treatment")
        assert "GROUP BY variant" in dataset.analysis_sql and ":max_day" not in dataset.analysis_sql
        assert dataset.summary().startswith("Dataset ready")

    def test_interim_query_stops_at_the_observed_days(self, examples):
        _, sql = examples
        spec = plan(sql, "q", "referral-day5")
        dataset = DataAgent(DataPolicy(), sql).run(spec)
        assert dataset.through_day == 4 and "day <= :max_day" in dataset.analysis_sql
        assert dataset.report.days_observed == 5 and dataset.ready

    def test_model_cannot_overrule_failed_checks(self, make_scenario):
        scenario = make_scenario(seed=21)
        with Warehouse() as wh:
            wh.load(simulate(scenario))
            with wh.connection:
                wh.connection.execute("UPDATE sessions SET fare = NULL WHERE session_id = 0")
                wh.connection.execute("UPDATE sessions SET ride_completed = 1 WHERE session_id = 0")
            with wh.sql_tool() as sql:
                spec = plan(sql, "q", scenario.name)
                says_ready = ScriptedLLM([json.dumps({"ready": True, "notes": "looks fine"})])
                dataset = DataAgent(says_ready, sql).run(spec)
                by_policy = DataAgent(DataPolicy(), sql).run(spec)
        assert not dataset.ready and dataset.filled_in == ("data_checks",)
        assert [c.name for c in dataset.report.failed] == ["outcomes_consistent"]
        assert "outcomes_consistent" in dataset.summary()
        assert not by_policy.ready

    def test_unparseable_verdicts(self, examples):
        _, sql = examples
        spec = plan(sql, "q", "referral_reward_clean")
        with pytest.raises(DataAgentError):
            DataAgent(ScriptedLLM(["fine"] * 2), sql, max_format_retries=1).run(spec)
