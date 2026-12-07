"""Tests for the Reporter, the orchestrator and the whole pipeline end to end."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from expagent.agents import Question, ScriptedLLM, last_tool_results, tool_use
from expagent.agents.analyst import Analysis
from expagent.agents.critic import IssueCode
from expagent.agents.data import Dataset
from expagent.agents.orchestrator import (
    TRANSITIONS,
    AgentModels,
    Orchestrator,
    PipelineConfig,
    Stage,
)
from expagent.agents.planner import DesignSpec
from expagent.agents.policies import DataPolicy, PlannerPolicy, ReporterPolicy
from expagent.agents.reporter import DecisionMemo, ReporterAgent, ReporterError
from expagent.simulator import Decision, load_scenario, simulate, simulate_pre_period
from expagent.warehouse import Warehouse

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"
EXPECTED = {
    # experiment: (baseline, no_critic, full)
    "referral_reward_clean": ("ship", "ship", "ship"),
    "surge_banner_srm": ("ship", "ship", "iterate"),
    "rider_discount_spillover": ("dont_ship", "dont_ship", "iterate"),
    "home_screen_redesign_novelty": ("ship", "ship", "ship"),
}


@pytest.fixture(scope="module")
def sql():
    with Warehouse() as wh:
        for path in sorted(EXAMPLES.glob("*.yaml")):
            scenario = load_scenario(path)
            wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario, 14))
        with wh.sql_tool() as tool:
            yield tool


def ask(sql, exp, config=None, models=None, text="Should we ship?"):
    orchestrator = Orchestrator(models or AgentModels.offline(), sql, config=config)
    return orchestrator.run(Question(text=text, experiment_id=exp))


class TestPipelineOffline:
    @pytest.mark.parametrize("exp", sorted(EXPECTED))
    @pytest.mark.parametrize(
        "index, config",
        [
            (0, PipelineConfig.baseline()),
            (1, PipelineConfig.no_critic()),
            (2, PipelineConfig.full()),
        ],
    )
    def test_decisions_on_the_examples(self, sql, exp, index, config):
        result = ask(sql, exp, config)
        assert result.succeeded and result.error is None
        assert result.decision == EXPECTED[exp][index]
        assert result.memo.decision is result.decision

    def test_stages_and_handoffs_of_a_full_run_with_a_revision(self, sql):
        result = ask(sql, "surge_banner_srm")
        assert result.stages == (
            Stage.PLAN,
            Stage.DATA,
            Stage.ANALYZE,
            Stage.CRITIQUE,
            Stage.ANALYZE,
            Stage.CRITIQUE,
            Stage.REPORT,
            Stage.DONE,
        )
        edges = [(str(h.sender), str(h.recipient), type(h.payload)) for h in result.handoffs]
        assert edges == [
            ("planner", "data", DesignSpec),
            ("data", "analyst", Dataset),
            ("analyst", "critic", Analysis),
            ("critic", "analyst", type(result.critiques[0])),
            ("analyst", "critic", Analysis),
            ("critic", "reporter", type(result.critiques[0])),
            ("reporter", "user", DecisionMemo),
        ]
        assert result.handoffs[3].note.startswith("revise: SRM")
        assert result.revisions == 1 and IssueCode.SRM in result.issue_codes
        assert result.analyses[1].request.feedback  # the second analysis got the feedback
        handoff_events = result.trace.filter(kind="handoff")
        assert [e.summary for e in handoff_events][0] == "planner -> data: DesignSpec"
        agents = {e.agent for e in result.trace.filter(kind="llm_call")}
        assert agents == {"planner", "data", "analyst", "reporter"}

    def test_every_transition_taken_is_allowed(self, sql):
        configs = (PipelineConfig.baseline(), PipelineConfig.no_critic(), PipelineConfig.full())
        for config in configs:
            result = ask(sql, "rider_discount_spillover", config)
            for a, b in zip(result.stages, result.stages[1:], strict=False):
                assert b in TRANSITIONS[a]

    def test_baseline_reads_the_registered_design(self, sql):
        result = ask(sql, "referral_reward_clean", PipelineConfig.baseline())
        assert result.spec is None and result.dataset is None and result.critiques == ()
        assert result.stages == (Stage.ANALYZE, Stage.REPORT, Stage.DONE)
        assert result.final_analysis.request.primary_metric == "ride_requested"
        assert result.memo.review_rounds == 0

    def test_the_review_cap(self, sql):
        stubborn = ScriptedLLM([json.dumps({"recommendation": "ship", "rationale": "x"})] * 2)
        models = AgentModels(
            planner=PlannerPolicy(), data=DataPolicy(), analyst=stubborn, reporter=ReporterPolicy()
        )
        result = ask(sql, "surge_banner_srm", PipelineConfig.full(max_revisions=1), models)
        assert len(result.analyses) == 2 and result.revisions == 1
        assert result.decision is Decision.ITERATE
        assert result.memo.overruled and result.memo.recommendation is Decision.SHIP
        assert "The review changed the decision to **iterate**" in result.memo.to_markdown()

    def test_usage_adds_up(self, sql):
        result = ask(sql, "referral_reward_clean")
        assert result.usage == result.trace.usage()


class TestFailures:
    def test_unknown_experiment_fails_cleanly(self, sql):
        result = ask(sql, "nope")
        assert not result.succeeded and result.stages == (Stage.PLAN, Stage.FAILED)
        assert result.error.startswith("plan failed: PlannerError") and result.memo is None
        assert result.decision is None
        assert result.trace.filter(agent="orchestrator")[0].summary == result.error

    def test_baseline_needs_an_experiment_id(self, sql):
        result = Orchestrator(AgentModels.offline(), sql, config=PipelineConfig.baseline()).run(
            "Did the referral reward work?"
        )
        assert result.stages[-1] is Stage.FAILED and "must name its experiment" in result.error

    def test_a_model_that_runs_out_fails_the_run(self, sql):
        models = AgentModels.single(ScriptedLLM([]))
        result = ask(sql, "referral_reward_clean", models=models)
        assert result.stages == (Stage.PLAN, Stage.FAILED)
        assert "ScriptExhaustedError" in result.error

    def test_illegal_transitions_are_bugs(self, sql, monkeypatch):
        orchestrator = Orchestrator(AgentModels.offline(), sql)
        monkeypatch.setattr(orchestrator, "_plan", lambda state: Stage.REPORT)
        with pytest.raises(RuntimeError, match="illegal transition plan -> report"):
            orchestrator.run(Question(text="q", experiment_id="referral_reward_clean"))

    def test_stepping_one_stage_at_a_time(self, sql):
        orchestrator = Orchestrator(AgentModels.offline(), sql, config=PipelineConfig.no_critic())
        state = orchestrator.start(Question(text="q", experiment_id="referral_reward_clean"))
        assert state.stage is Stage.PLAN and not state.finished
        assert orchestrator.step(state) is Stage.DATA and state.spec is not None
        partial = orchestrator.result(state)
        assert partial.stages == (Stage.PLAN, Stage.DATA) and not partial.succeeded
        while not state.finished:
            orchestrator.step(state)
        assert orchestrator.result(state).decision is Decision.SHIP
        with pytest.raises(RuntimeError, match="already done"):
            orchestrator.step(state)

    def test_config_validation(self):
        with pytest.raises(ValidationError, match="need the Planner"):
            PipelineConfig(use_planner=False)
        assert PipelineConfig.baseline().name == "baseline"


class TestReporter:
    def test_memo_content_and_markdown(self, sql):
        result = ask(sql, "rider_discount_spillover")
        memo = result.memo
        assert memo.decision is Decision.ITERATE and memo.review_rounds == 2
        assert memo.next_steps[0] == "Re-run as a city-day switchback before sizing the launch."
        markdown = memo.to_markdown()
        for heading in ("# Decision memo: rider_discount_spillover", "## Results", "## Next steps"):
            assert heading in markdown
        assert "**Decision: ITERATE" in markdown and "| fare | guardrail (breached) |" in markdown
        assert "**INTERFERENCE** (resolved)" in markdown
        table = [line for line in markdown.splitlines() if line.startswith("|")]
        assert len(table) == 2 + 3  # header, separator, primary and two guardrails

    def test_the_model_writes_prose_but_cannot_change_the_decision(self, sql):
        result = ask(sql, "surge_banner_srm")
        draft = {"headline": "Ship it now!", "summary": "Great result.", "next_steps": ["Ship"]}
        memo = ReporterAgent(ScriptedLLM([json.dumps(draft)])).run(result.final_analysis)
        # Without a review the analysis's own recommendation stands, whatever the prose says.
        assert memo.decision is result.final_analysis.recommendation
        assert memo.headline == "Ship it now!" and memo.next_steps == ("Ship",)

    def test_unparseable_drafts(self, sql):
        result = ask(sql, "referral_reward_clean")
        with pytest.raises(ReporterError):
            ReporterAgent(ScriptedLLM(["A memo."] * 2), max_format_retries=1).run(
                result.final_analysis
            )


def test_end_to_end_with_scripted_models(sql):
    """Every agent driven by its own ScriptedLLM, reacting to tool results."""
    exp = "surge_banner_srm"
    planner = ScriptedLLM(
        [
            tool_use(("describe_experiment", {"experiment_id": exp})),
            tool_use(("power_plan", {"experiment_id": exp, "metric": "ride_completed"})),
            json.dumps({"experiment_id": exp, "relative_mde": 0.03}),
        ]
    )
    data = ScriptedLLM(
        [tool_use(("data_checks", {"experiment_id": exp})), json.dumps({"ready": True})]
    )

    def verdict(request):
        srm = last_tool_results(request)[0]
        if srm.startswith("SRM DETECTED"):
            return json.dumps({"recommendation": "iterate", "rationale": "SRM: " + srm[:60]})
        return json.dumps({"recommendation": "ship", "rationale": "clean"})

    analyst = ScriptedLLM([tool_use(("srm_check", {"experiment_id": exp})), verdict])
    reporter = ScriptedLLM(
        [json.dumps({"headline": "Fix the assignment first.", "summary": "SRM detected."})]
    )
    models = AgentModels(planner=planner, data=data, analyst=analyst, reporter=reporter)
    result = ask(sql, exp, models=models)

    assert result.succeeded and result.decision is Decision.ITERATE
    assert result.revisions == 0  # the scripted analyst checked SRM itself
    assert result.spec.filled_in == () and result.dataset.filled_in == ()
    # The analyst never tested the metrics; the agent filled them in for the memo.
    assert result.final_analysis.filled_in == (
        "metric_test:ride_completed",
        "metric_test:ride_requested",
    )
    for llm in (planner, data, analyst, reporter):
        llm.assert_exhausted()
    assert "Fix the assignment first." in result.memo.to_markdown()
