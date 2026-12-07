"""Tests for the Analyst agent, its request and output types, and its offline policy."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from expagent.agents import ScriptedLLM, Trace, tool_use
from expagent.agents.analyst import (
    DEFAULT_GUARDRAIL_TOLERANCE,
    AnalysisRequest,
    AnalystAgent,
    AnalystError,
    assess_guardrail,
    run_analyst_baseline,
)
from expagent.agents.policies import AnalystPolicy, tool_records
from expagent.simulator import Decision, load_scenario, simulate
from expagent.stats import SequentialStatus, TestKind, TestResult
from expagent.warehouse import Warehouse, default_catalog, fetch_design, metric_test

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"
CATALOG = default_catalog()
VERDICT = json.dumps({"recommendation": "ship", "rationale": "Primary is up, guardrails fine."})


@pytest.fixture(scope="module")
def examples():
    """A warehouse with the four example experiments, plus a 3-day snapshot of one."""
    with Warehouse() as wh:
        for path in sorted(EXAMPLES.glob("*.yaml")):
            wh.load(simulate(load_scenario(path)))
        clean = simulate(load_scenario(EXAMPLES / "referral_reward_clean.yaml"))
        wh.load(clean, experiment_id="referral-day3", observed_days=3)
        with wh.sql_tool() as sql:
            yield wh, sql


def result(lift: float, p: float) -> TestResult:
    return TestResult(
        test=TestKind.DELTA_METHOD_RATIO_Z,
        alpha=0.05,
        n_control=100,
        n_treatment=100,
        control_estimate=1.0,
        treatment_estimate=1 + lift,
        absolute_effect=lift,
        standard_error=0.01,
        statistic=lift / 0.01,
        p_value=p,
        ci_lower=lift - 0.02,
        ci_upper=lift + 0.02,
        relative_lift=lift,
        relative_ci_lower=lift - 0.02,
        relative_ci_upper=lift + 0.02,
    )


class TestRequest:
    def test_from_design_final_read(self, examples):
        _, sql = examples
        design = fetch_design(sql, "rider_discount_spillover")
        req = AnalysisRequest.from_design(design)
        assert req.primary_metric == "ride_completed"
        assert req.guardrail_metrics == ("wait_time", "fare")
        assert req.guardrail_tolerances == {"wait_time": 0.02, "fare": DEFAULT_GUARDRAIL_TOLERANCE}
        assert req.higher_is_better == {"ride_completed": True, "wait_time": False, "fare": True}
        assert not req.interim and req.n_days_planned == 14
        assert req.question == design.hypothesis

    def test_from_design_interim_read(self, examples):
        _, sql = examples
        design = fetch_design(sql, "referral-day3")
        assert design.days_observed == 3 and not design.complete
        req = AnalysisRequest.from_design(design, question="Can we ship early?")
        assert req.interim and req.through_day == 2 and req.question == "Can we ship early?"

    def test_feedback_and_validation(self):
        req = AnalysisRequest(experiment_id="e", primary_metric="fare")
        assert req.with_feedback(["SRM: broken"]).feedback == ("SRM: broken",)
        with pytest.raises(ValidationError):
            AnalysisRequest(experiment_id="e", primary_metric="fare", surprise=1)


class TestGuardrailRule:
    @pytest.mark.parametrize(
        "lift, p, higher_is_better, breached",
        [
            (-0.05, 0.001, True, True),  # significant drop beyond 2%
            (-0.05, 0.20, True, False),  # not significant
            (-0.01, 0.001, True, False),  # significant but within tolerance
            (0.05, 0.001, True, False),  # an improvement
            (0.05, 0.001, False, True),  # wait time up 5%
            (-0.05, 0.001, False, False),  # wait time down
        ],
    )
    def test_breach(self, lift, p, higher_is_better, breached):
        reading = assess_guardrail(
            "m", result(lift, p), tolerance=0.02, higher_is_better=higher_is_better
        )
        assert reading.breached is breached


class TestAgentWithScriptedModel:
    def test_numbers_come_from_tools_and_missing_tests_are_filled_in(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "referral_reward_clean"))
        call = ("metric_test", {"experiment_id": req.experiment_id, "metric": "ride_requested"})
        llm = ScriptedLLM([tool_use(call), VERDICT])
        trace = Trace()
        analysis = AnalystAgent(llm, sql, trace=trace).run(req)
        expected = metric_test(sql, CATALOG.get("ride_requested"), req.experiment_id)
        assert analysis.primary == expected
        assert analysis.recommendation is Decision.SHIP
        # The model never tested the guardrail, so the agent did.
        assert analysis.filled_in == ("metric_test:wait_time",)
        assert [g.metric for g in analysis.guardrails] == ["wait_time"]
        assert analysis.tools_used == ("metric_test",) and analysis.steps == 2
        assert analysis.srm is None and analysis.trend is None and analysis.interim is None
        assert len(trace.filter(agent="analyst", kind="llm_call")) == 2
        llm.assert_exhausted()

    def test_prompt_carries_the_request_and_schema(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "surge_banner_srm"))
        llm = ScriptedLLM([VERDICT])
        AnalystAgent(llm, sql).run(req.with_feedback(["SRM: check the split"]))
        sent = llm.requests[0]
        assert "srm_check" in [t.name for t in sent.tools]
        assert "run_sql" in [t.name for t in sent.tools]
        assert "SRM: check the split" in sent.messages[0].content
        assert '"recommendation"' in sent.messages[0].content
        assert "pre-registered primary metric" in sent.system

    def test_a_test_with_other_settings_is_not_used_for_the_reading(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "referral_reward_clean"))
        exp = req.experiment_id
        one_sided = {"experiment_id": exp, "metric": "ride_requested", "alternative": "greater"}
        early = {"experiment_id": exp, "metric": "wait_time", "through_day": 3}
        llm = ScriptedLLM([tool_use(("metric_test", one_sided), ("metric_test", early)), VERDICT])
        analysis = AnalystAgent(llm, sql).run(req)
        assert analysis.primary.alternative == "two-sided"
        assert set(analysis.filled_in) == {"metric_test:ride_requested", "metric_test:wait_time"}

    def test_bad_json_is_retried_then_accepted(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "referral_reward_clean"))
        llm = ScriptedLLM(["I think we should ship.", f"```json\n{VERDICT}\n```"])
        analysis = AnalystAgent(llm, sql).run(req)
        assert analysis.recommendation is Decision.SHIP and analysis.steps == 2
        correction = llm.requests[1].messages[-1].content
        assert correction.startswith("Your answer couldn't be used") and "no JSON" in correction

    def test_gives_up_after_the_retries(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "referral_reward_clean"))
        bad = json.dumps({"recommendation": "launch", "rationale": "x"})
        with pytest.raises(AnalystError, match="no usable verdict after 3"):
            AnalystAgent(ScriptedLLM([bad] * 3), sql, max_format_retries=2).run(req)


class TestPolicy:
    @pytest.mark.parametrize(
        "experiment, naive, thorough",
        [
            ("referral_reward_clean", "ship", "ship"),
            ("surge_banner_srm", "ship", "iterate"),
            ("rider_discount_spillover", "dont_ship", "dont_ship"),
            ("referral-day3", "ship", "iterate"),
        ],
    )
    def test_naive_and_thorough_recommendations(self, examples, experiment, naive, thorough):
        _, sql = examples
        got_naive = run_analyst_baseline(AnalystPolicy(), sql, experiment)
        got_thorough = run_analyst_baseline(AnalystPolicy(thorough=True), sql, experiment)
        assert (got_naive.recommendation, got_thorough.recommendation) == (naive, thorough)
        assert got_naive.srm is None and got_thorough.srm is not None
        assert not got_naive.filled_in and not got_thorough.filled_in

    def test_interim_read_uses_the_boundary(self, examples):
        _, sql = examples
        analysis = run_analyst_baseline(AnalystPolicy(thorough=True), sql, "referral-day3")
        assert analysis.interim is not None
        assert analysis.interim.status is SequentialStatus.CONTINUE
        assert analysis.primary.significant  # nominally significant, but not past the boundary
        assert analysis.request.through_day == 2

    def test_feedback_makes_the_naive_policy_check(self, examples):
        _, sql = examples
        req = AnalysisRequest.from_design(fetch_design(sql, "surge_banner_srm"))
        analysis = AnalystAgent(AnalystPolicy(), sql).run(req.with_feedback(["SRM: check it"]))
        assert analysis.recommendation is Decision.ITERATE and analysis.srm.mismatch
        for code in ("INTERFERENCE", "UNDERPOWERED"):
            again = AnalystAgent(AnalystPolicy(), sql).run(req.with_feedback([f"{code}: x"]))
            assert again.recommendation is Decision.ITERATE

    def test_policy_call_ids_are_unique(self, examples):
        _, sql = examples
        policy = AnalystPolicy(thorough=True)
        req = AnalysisRequest.from_design(fetch_design(sql, "rider_discount_spillover"))
        AnalystAgent(policy, sql).run(req)
        # Re-create the final request the policy saw: its ids never repeat.
        llm = ScriptedLLM([lambda r: policy.complete(r)] * 3, renumber_tool_ids=False)
        AnalystAgent(llm, sql).run(req)
        ids = [c.id for m in llm.requests[-1].messages for c in m.tool_calls]
        assert len(ids) == len(set(ids)) == 5
        assert all(r.output is not None for r in tool_records(llm.requests[-1]))
