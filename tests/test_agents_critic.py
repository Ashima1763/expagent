"""Tests for the Critic: each rule check, the judge hook and the revise loop."""

import json
from pathlib import Path

import pytest

from expagent.agents import Question, ScriptedLLM, Trace
from expagent.agents.analyst import AnalystAgent, AnalystVerdict
from expagent.agents.critic import (
    PRIORITY,
    CriticAgent,
    CritiqueVerdict,
    IssueCode,
    Severity,
    final_decision,
    issues_json,
    review_loop,
)
from expagent.agents.data import DataAgent
from expagent.agents.planner import PlannerAgent
from expagent.agents.policies import AnalystPolicy, DataPolicy, PlannerPolicy
from expagent.simulator import (
    Decision,
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    TreatmentEffect,
    load_scenario,
    simulate,
    simulate_pre_period,
)
from expagent.warehouse import Warehouse

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"


def novelty_scenario() -> ExperimentScenario:
    return ExperimentScenario(
        name="critic-novelty",
        hypothesis="A new home screen increases requests.",
        primary_metric=Metric.RIDE_REQUESTED,
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.02),),
        pathologies=Pathologies(
            novelty=NoveltyConfig(enabled=True, initial_multiplier=8.0, half_life_days=2.0)
        ),
        marketplace=MarketplaceConfig(n_riders=40_000, n_drivers=4_000),
        seed=1,
    )


def flat_completed_scenario() -> ExperimentScenario:
    """Rider-randomized, shared-supply primary metric, no effect, small market."""
    return ExperimentScenario(
        name="critic-flat",
        hypothesis="A new pickup note increases completed rides.",
        primary_metric=Metric.RIDE_COMPLETED,
        marketplace=MarketplaceConfig(n_riders=3_000, n_drivers=300),
        seed=4,
    )


@pytest.fixture(scope="module")
def env():
    """Warehouse with the examples, two snapshots, a novelty test and a flat test."""
    with Warehouse() as wh:
        for path in sorted(EXAMPLES.glob("*.yaml")):
            scenario = load_scenario(path)
            wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario, 14))
        clean = load_scenario(EXAMPLES / "referral_reward_clean.yaml")
        result = simulate(clean)
        pre = simulate_pre_period(clean, 14)
        wh.load(result, experiment_id="ref-day3", observed_days=3, pre_period=pre)
        wh.load(result, experiment_id="ref-day6", observed_days=6, pre_period=pre)
        for scenario in (novelty_scenario(), flat_completed_scenario()):
            wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario, 14))
        with wh.sql_tool() as sql:
            yield sql


def spec_for(sql, exp: str, mde: float | None = None):
    text = "Ship it?" if mde is None else f"Ship it? MDE of {mde * 100:g}%"
    return PlannerAgent(PlannerPolicy(), sql).run(Question(text=text, experiment_id=exp))


def analyse(sql, spec, verdict: dict | None = None, *, thorough: bool = False):
    if verdict is None:
        llm = AnalystPolicy(thorough=thorough)
    else:
        llm = ScriptedLLM([json.dumps(verdict)])
    return AnalystAgent(llm, sql).run(spec.analysis_request())


def ship(*evidence: str) -> dict:
    return {"recommendation": "ship", "rationale": "Looks good.", "evidence_metrics": evidence}


class TestRules:
    def test_clean_experiment_is_approved(self, env):
        spec = spec_for(env, "referral_reward_clean")
        critique = CriticAgent(env).review(spec, analyse(env, spec))
        assert critique.verdict is CritiqueVerdict.APPROVE and critique.issues == ()
        assert not critique.srm.mismatch and not critique.trend.fading
        assert critique.interim is None

    def test_srm_blocks_until_the_analysis_says_iterate(self, env):
        spec = spec_for(env, "surge_banner_srm")
        naive = CriticAgent(env).review(spec, analyse(env, spec))
        srm = next(i for i in naive.issues if i.code is IssueCode.SRM)
        assert srm.open and srm.required_decision is Decision.ITERATE
        assert srm.message.startswith("SRM DETECTED")
        assert naive.feedback()[0].startswith("SRM: SRM DETECTED") and "Fix:" in naive.feedback()[0]
        thorough = CriticAgent(env).review(spec, analyse(env, spec, thorough=True))
        assert thorough.verdict is CritiqueVerdict.APPROVE
        assert all(i.resolved for i in thorough.issues if i.severity is Severity.BLOCKING)

    def test_peeking_before_the_boundary(self, env):
        spec = spec_for(env, "ref-day3")
        critique = CriticAgent(env).review(spec, analyse(env, spec))
        assert [i.code for i in critique.open_issues] == [IssueCode.PEEKING]
        assert critique.interim.status == "continue" and "day 3 of 14" in critique.issues[0].message

    def test_an_interim_read_past_the_boundary_is_only_a_warning(self, env):
        spec = spec_for(env, "ref-day6")
        critique = CriticAgent(env).review(spec, analyse(env, spec))
        assert critique.interim.reject
        assert critique.verdict is CritiqueVerdict.APPROVE
        assert [(i.code, i.severity) for i in critique.issues] == [
            (IssueCode.PEEKING, Severity.WARNING)
        ]

    def test_interference_blocks_a_significant_effect(self, env):
        spec = spec_for(env, "rider_discount_spillover")
        critique = CriticAgent(env).review(spec, analyse(env, spec, ship("ride_completed")))
        codes = [i.code for i in critique.open_issues]
        assert codes == [IssueCode.INTERFERENCE, IssueCode.GUARDRAIL]
        analysis = analyse(env, spec, ship("ride_completed"))
        assert final_decision(analysis, critique) is Decision.ITERATE

    def test_interference_on_a_null_is_a_warning_but_underpowered_blocks(self, env):
        spec = spec_for(env, "critic-flat")
        assert not spec.power_plan.adequately_powered
        analysis = analyse(env, spec)
        assert not analysis.primary.significant and analysis.recommendation is Decision.DONT_SHIP
        critique = CriticAgent(env).review(spec, analysis)
        by_code = {i.code: i for i in critique.issues}
        assert by_code[IssueCode.INTERFERENCE].severity is Severity.WARNING
        assert by_code[IssueCode.UNDERPOWERED].open
        assert by_code[IssueCode.UNDERPOWERED].required_decision is Decision.ITERATE

    def test_a_significant_underpowered_result_is_a_warning(self, env):
        spec = spec_for(env, "referral_reward_clean", mde=0.005)
        assert not spec.power_plan.adequately_powered
        critique = CriticAgent(env).review(spec, analyse(env, spec))
        issue = next(i for i in critique.issues if i.code is IssueCode.UNDERPOWERED)
        assert issue.severity is Severity.WARNING and "winner's curse" in issue.message
        assert critique.verdict is CritiqueVerdict.APPROVE

    def test_novelty(self, env):
        spec = spec_for(env, "critic-novelty")
        naive = CriticAgent(env).review(spec, analyse(env, spec))
        assert [i.code for i in naive.open_issues] == [IssueCode.NOVELTY]
        assert naive.trend.fading and naive.open_issues[0].message.startswith("FADING LIFT")
        assert CriticAgent(env).review(spec, analyse(env, spec, thorough=True)).verdict == "approve"

    def test_unsupported_ship(self, env):
        spec = spec_for(env, "critic-flat")
        critique = CriticAgent(env).review(spec, analyse(env, spec, ship("ride_completed")))
        assert IssueCode.UNSUPPORTED_SHIP in [i.code for i in critique.open_issues]
        unsupported = next(i for i in critique.issues if i.code is IssueCode.UNSUPPORTED_SHIP)
        assert unsupported.required_decision is Decision.DONT_SHIP

    def test_multiplicity_uses_holm_over_the_evidence(self, env):
        spec = spec_for(env, "referral_reward_clean")
        analysis = analyse(env, spec, ship("ride_requested", "fare"))
        # Make the primary result marginal; the second metric is far from significant.
        marginal = analysis.primary.model_copy(update={"p_value": 0.04})
        analysis = analysis.model_copy(update={"primary": marginal})
        critique = CriticAgent(env).review(spec, analysis)
        multiplicity = next(i for i in critique.issues if i.code is IssueCode.MULTIPLICITY)
        assert multiplicity.open and "ride_requested 0.08" in multiplicity.message
        # One metric of evidence, or guardrails among it, isn't a family.
        single = analysis.model_copy(
            update={"verdict": AnalystVerdict.model_validate(ship("ride_requested", "wait_time"))}
        )
        assert IssueCode.MULTIPLICITY not in CriticAgent(env).review(spec, single).codes

    def test_data_quality(self, env):
        spec = spec_for(env, "referral_reward_clean")
        dataset = DataAgent(DataPolicy(), env).run(spec)
        broken = dataset.model_copy(update={"ready": False})
        critique = CriticAgent(env).review(spec, analyse(env, spec), broken)
        assert critique.open_issues[0].code is IssueCode.DATA_QUALITY
        assert CriticAgent(env).review(spec, analyse(env, spec), dataset).issues == ()

    def test_issues_are_ordered_blocking_first_by_priority(self, env):
        spec = spec_for(env, "surge_banner_srm")
        critique = CriticAgent(env).review(spec, analyse(env, spec))
        blocking = [i for i in critique.issues if i.severity is Severity.BLOCKING]
        assert critique.issues[: len(blocking)] == tuple(blocking)
        indices = [PRIORITY.index(i.code) for i in blocking]
        assert indices == sorted(indices)
        assert json.loads(issues_json(critique))[0]["code"] == "SRM"


class TestFinalDecision:
    def test_the_most_serious_open_issue_wins(self, env):
        spec = spec_for(env, "rider_discount_spillover")
        analysis = analyse(env, spec, ship("ride_completed"))
        critique = CriticAgent(env).review(spec, analysis)
        assert final_decision(analysis, critique) is Decision.ITERATE  # over GUARDRAIL's no
        no_interference = spec.model_copy(update={"interference_risk": None})
        critique = CriticAgent(env).review(no_interference, analysis)
        assert final_decision(analysis, critique) is Decision.DONT_SHIP

    def test_no_critique_keeps_the_recommendation(self, env):
        spec = spec_for(env, "surge_banner_srm")
        analysis = analyse(env, spec)
        assert final_decision(analysis, None) is Decision.SHIP


class TestReviewLoop:
    def run(self, sql, exp, llm, **kwargs):
        spec = spec_for(sql, exp)
        analyst, critic = AnalystAgent(llm, sql), CriticAgent(sql)
        return review_loop(analyst, critic, spec, spec.analysis_request(), **kwargs)

    def test_naive_analyst_is_corrected_in_one_revision(self, env):
        result = self.run(env, "surge_banner_srm", AnalystPolicy())
        assert [a.recommendation for a in result.analyses] == ["ship", "iterate"]
        assert result.approved and result.revisions == 1 and result.decision is Decision.ITERATE
        assert IssueCode.SRM in result.issue_codes
        second = result.analyses[1].request.feedback
        assert any(f.startswith("SRM:") for f in second) and result.analyses[1].srm.mismatch

    def test_clean_experiment_needs_no_revision(self, env):
        result = self.run(env, "referral_reward_clean", AnalystPolicy())
        assert result.revisions == 0 and result.approved and result.decision is Decision.SHIP

    def test_retry_cap_with_a_stubborn_analyst(self, env):
        stubborn = ScriptedLLM([json.dumps(ship("ride_completed"))] * 3)
        result = self.run(env, "surge_banner_srm", stubborn, max_revisions=2)
        assert len(result.analyses) == 3 and not result.approved
        assert result.decision is Decision.ITERATE  # the open SRM issue decides
        assert [c.round for c in result.critiques] == [1, 2, 3]

    def test_no_revisions_allowed(self, env):
        result = self.run(env, "surge_banner_srm", AnalystPolicy(), max_revisions=0)
        assert result.revisions == 0 and not result.approved
        assert result.final_analysis.recommendation is Decision.SHIP
        assert result.decision is Decision.ITERATE
        with pytest.raises(ValueError):
            self.run(env, "surge_banner_srm", AnalystPolicy(), max_revisions=-1)


class TestJudge:
    def judged(self, sql, reply_text):
        spec = spec_for(sql, "referral_reward_clean")
        judge = ScriptedLLM([reply_text])
        trace = Trace()
        critique = CriticAgent(sql, judge=judge, trace=trace).review(spec, analyse(sql, spec))
        return critique, judge, trace

    def test_blocking_judge_issue(self, env):
        verdict = {
            "issues": [
                {
                    "message": "The rationale cites a 9% lift no tool reported.",
                    "blocking": True,
                    "required_decision": "dont_ship",
                }
            ]
        }
        critique, judge, trace = self.judged(env, json.dumps(verdict))
        assert critique.verdict is CritiqueVerdict.REVISE
        assert critique.open_issues[0].code is IssueCode.JUDGE
        prompt = judge.requests[0].messages[0].content
        assert "Recommendation: ship" in prompt and "- none" in prompt
        assert critique.usage.total_tokens > 0
        assert trace.filter(agent="critic-judge", kind="llm_call")
        assert trace.filter(agent="critic", kind="note")[0].summary.endswith("revise")

    def test_non_blocking_and_unparseable_judges_only_warn(self, env):
        soft = {"issues": [{"message": "Mention the interval.", "blocking": True}]}
        critique, _, _ = self.judged(env, json.dumps(soft))  # blocking without a decision
        assert critique.verdict is CritiqueVerdict.APPROVE
        assert critique.issues[0].severity is Severity.WARNING
        critique, _, _ = self.judged(env, "Looks fine to me.")
        assert critique.issues[0].code is IssueCode.JUDGE and "couldn't be parsed" in (
            critique.issues[0].message
        )
        critique, _, _ = self.judged(env, json.dumps({"issues": []}))
        assert critique.issues == ()
