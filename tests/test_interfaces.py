"""Tests for the CLI, the pipeline helpers, the demo helpers and the optional adapters."""

import json
import sys
from pathlib import Path

import pytest

from expagent.agents import Question
from expagent.agents.orchestrator import AgentModels, Orchestrator, PipelineConfig, Stage
from expagent.agents.policies import AnalystPolicy
from expagent.cli import build_parser, main
from expagent.demo import critique_frame, custom_scenario, example_scenarios, trace_frame
from expagent.pipeline import Provider, load_scenario_into, make_models, run_scenario
from expagent.simulator import Decision, Metric, Unit
from expagent.warehouse import Warehouse

ROOT = Path(__file__).parents[1]
SRM_EXAMPLE = ROOT / "scenarios" / "examples" / "surge_banner_srm.yaml"


class TestPipelineHelpers:
    def test_make_models(self):
        offline = make_models()
        assert isinstance(offline.analyst, AnalystPolicy) and not offline.analyst.thorough
        assert make_models(Provider.OFFLINE_THOROUGH).analyst.thorough
        with pytest.raises(ValueError, match="needs a model name"):
            make_models("anthropic")
        with pytest.raises(ValueError):
            make_models("gemini")

    def test_real_providers_need_their_sdk(self):
        for provider, package in (("anthropic", "anthropic"), ("openai", "openai")):
            try:
                __import__(package)
            except ImportError:
                with pytest.raises(ImportError, match="expagent\\[llm\\]"):
                    make_models(provider, "some-model")

    def test_run_scenario(self, tmp_path):
        scenario = custom_scenario(lift=0.06, n_riders=6_000, srm_share=0.56)
        db = tmp_path / "demo.sqlite"
        full = run_scenario(scenario, database=db)
        assert full.succeeded and full.decision is Decision.ITERATE
        assert full.question.text.startswith("Should we ship this?")
        assert db.exists()
        baseline = run_scenario(scenario, pipeline="baseline", question="Ship?")
        assert baseline.decision is Decision.SHIP and baseline.question.text == "Ship?"

    def test_interim_read(self):
        scenario = custom_scenario(lift=0.03, n_riders=6_000)
        result = run_scenario(scenario, observed_days=4)
        assert result.spec.through_day == 3

    def test_load_scenario_into_skips_the_pre_period_for_switchbacks(self):
        scenario = custom_scenario(lift=0.02, n_riders=2_000, unit="city_day")
        with Warehouse() as wh:
            load_scenario_into(wh, scenario)
            assert wh.row_counts()["pre_period_sessions"] == 0


class TestCommandLine:
    def test_run(self, tmp_path, capsys):
        memo, trace = tmp_path / "memo.md", tmp_path / "trace.jsonl"
        args = ["run", "--scenario", str(SRM_EXAMPLE), "--memo", str(memo), "--trace", str(trace)]
        code = main(args)
        out = capsys.readouterr().out
        assert code == 0
        assert "# Decision memo: surge_banner_srm" in out
        assert "Decision: iterate  (pipeline full: plan -> data" in out
        assert "Scenario's expected decision: iterate" in out
        assert memo.read_text().startswith("# Decision memo")
        kinds = {json.loads(line)["kind"] for line in trace.read_text().splitlines()}
        assert kinds == {"llm_call", "tool_call", "handoff", "note"}

    def test_baseline_pipeline(self, capsys):
        assert main(["run", "--scenario", str(SRM_EXAMPLE), "--pipeline", "baseline"]) == 0
        assert "Decision: ship  (pipeline baseline: analyze -> report -> done)" in (
            capsys.readouterr().out
        )

    def test_errors(self, capsys):
        assert main(["run", "--scenario", str(SRM_EXAMPLE), "--llm", "openai"]) == 2
        assert "needs a model name" in capsys.readouterr().err
        assert main(["run", "--scenario", "missing.yaml"]) == 2
        with pytest.raises(SystemExit):
            main(["run"])

    def test_bench_delegates(self, tmp_path, capsys):
        args = ["bench", "--seeds", "1", "--per-category", "1", "--scale", "0.1"]
        assert main([*args, "--out", str(tmp_path)]) == 0
        assert (tmp_path / "tables.md").exists()

    def test_parser_lists_the_commands(self):
        help_text = build_parser().format_help()
        assert "run" in help_text and "bench" in help_text
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--version"])


class TestDemoHelpers:
    def test_examples(self):
        examples = example_scenarios()
        assert set(examples) == {
            "home_screen_redesign_novelty",
            "referral_reward_clean",
            "rider_discount_spillover",
            "surge_banner_srm",
        }
        assert example_scenarios(ROOT / "nowhere") == {}

    def test_custom_scenario(self):
        plain = custom_scenario(lift=0.04)
        assert plain.true_lift(Metric.RIDE_REQUESTED) == 0.04
        assert not plain.pathologies.srm.enabled and not plain.pathologies.spillover.enabled
        loaded = custom_scenario(
            lift=0.05,
            primary_metric="ride_completed",
            unit="driver",
            wait_time_lift=0.08,
            srm_share=0.55,
            novelty_multiplier=5.0,
            spillover=0.4,
        )
        assert loaded.unit is Unit.DRIVER and loaded.primary_metric is Metric.RIDE_COMPLETED
        assert loaded.true_lift(Metric.WAIT_TIME) == 0.08
        p = loaded.pathologies
        assert p.srm.actual_treatment_share == 0.55 and p.novelty.initial_multiplier == 5.0
        assert p.spillover.control_contamination == 0.4

    def test_tables_from_a_run(self):
        result = run_scenario(custom_scenario(lift=0.05, n_riders=5_000, srm_share=0.56))
        issues = critique_frame(result)
        assert list(issues.columns) == ["round", "code", "severity", "resolved", "message"]
        assert "SRM" in set(issues["code"])
        trace = trace_frame(result)
        assert len(trace) == len(result.trace) and set(trace["kind"]) >= {"handoff"}


class TestLangGraphAdapter:
    def test_clear_error_without_langgraph(self, monkeypatch):
        from expagent.agents.langgraph_adapter import build_graph

        monkeypatch.setitem(sys.modules, "langgraph", None)
        monkeypatch.setitem(sys.modules, "langgraph.graph", None)
        with Warehouse() as wh, wh.sql_tool() as sql:
            with pytest.raises(ImportError, match="expagent\\[langgraph\\]"):
                build_graph(Orchestrator(AgentModels.offline(), sql))

    @pytest.mark.parametrize("config", [PipelineConfig.full(), PipelineConfig.baseline()])
    def test_same_result_as_the_core_orchestrator(self, config):
        pytest.importorskip("langgraph")
        from expagent.agents.langgraph_adapter import run_with_langgraph

        scenario = custom_scenario(lift=0.05, n_riders=5_000, srm_share=0.56)
        with Warehouse() as wh:
            load_scenario_into(wh, scenario)
            with wh.sql_tool() as sql:
                question = Question(text="Ship?", experiment_id="demo")
                core = Orchestrator(AgentModels.offline(), sql, config=config).run(question)
                graph = run_with_langgraph(
                    Orchestrator(AgentModels.offline(), sql, config=config), question
                )
        assert graph.stages == core.stages and graph.stages[-1] is Stage.DONE
        assert graph.decision is core.decision


def test_streamlit_app_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
