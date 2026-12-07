"""Tests for the ready-made warehouse and stats tools, and a scripted agent using them.

The tools wrap code that is already tested, so these tests check the wrapping: the
tool's answer equals calling the wrapped function directly, bad calls come back as
error outcomes the model can read, and a scripted agent can go from a question to a
verdict through the tool loop.
"""

import json
from pathlib import Path

import pytest

from expagent.agents import (
    LLMRequest,
    ScriptedLLM,
    ToolCall,
    Trace,
    last_tool_results,
    run_tool_loop,
    tool_use,
    warehouse_toolkit,
)
from expagent.simulator import Unit, load_scenario, simulate
from expagent.stats import SequentialStatus, srm_check_from_assignments
from expagent.warehouse import (
    SQLGuardrails,
    Warehouse,
    default_catalog,
    metric_test,
    schema_text,
)

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"
CATALOG = default_catalog()
EXPECTED_TOOLS = [
    "describe_schema",
    "list_metrics",
    "describe_experiment",
    "run_sql",
    "srm_check",
    "metric_test",
    "daily_lift",
    "interim_check",
    "power_plan",
    "data_checks",
]


@pytest.fixture(scope="module")
def sql(loaded):
    wh, _ = loaded
    with wh.sql_tool(SQLGuardrails(max_rows=100, timeout_s=2.0)) as tool:
        yield tool


@pytest.fixture(scope="module")
def toolkit(sql):
    return warehouse_toolkit(sql)


def run(toolkit, name, **arguments):
    return toolkit.execute(ToolCall(id="c1", name=name, arguments=arguments))


RIDER_EXP = "wh-rider-5"  # the rider experiment in conftest's ``loaded`` warehouse


def test_registry_contents(toolkit):
    assert toolkit.names == EXPECTED_TOOLS
    for spec in toolkit.specs():
        assert spec.parameters["type"] == "object" and len(spec.description) > 40
    assert toolkit.get("metric_test").spec().parameters["required"] == [
        "experiment_id",
        "metric",
    ]


def test_describe_schema_and_metrics(toolkit):
    assert run(toolkit, "describe_schema").output == schema_text()
    assert run(toolkit, "list_metrics").output == CATALOG.describe()
    out = run(toolkit, "list_metrics", verbose=True)
    assert out.is_error and "Extra inputs are not permitted" in out.output


class TestRunSQL:
    def test_counts_rows(self, toolkit, loaded):
        _, results = loaded
        out = run(
            toolkit,
            "run_sql",
            sql="SELECT experiment_id, COUNT(*) AS n FROM sessions "
            "GROUP BY experiment_id ORDER BY experiment_id",
        )
        assert not out.is_error and out.output.startswith("experiment_id | n")
        counts = {r[0]: r[1] for r in out.value.rows}
        for result, _ in results.values():
            assert counts[result.scenario.name] == len(result.sessions)

    def test_row_limit_is_clamped_to_the_guardrail(self, toolkit):
        out = run(toolkit, "run_sql", sql="SELECT session_id FROM sessions", max_rows=1_000)
        assert out.value.n_rows == 100 and out.value.truncated
        assert "truncated by the row limit" in out.output

    def test_row_limit_over_the_schema_maximum_is_invalid(self, toolkit):
        out = run(toolkit, "run_sql", sql="SELECT 1", max_rows=5_000)
        assert out.is_error and out.error_type == "invalid_arguments"

    @pytest.mark.parametrize(
        "query, error_type",
        [
            ("DELETE FROM sessions", "UnsafeQueryError"),
            ("SELECT * FROM no_such_table", "QueryError"),
        ],
    )
    def test_errors_are_reported(self, toolkit, loaded, query, error_type):
        wh, _ = loaded
        before = wh.connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        out = run(toolkit, "run_sql", sql=query)
        assert out.is_error and out.error_type == error_type
        assert wh.connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == before


class TestStatsTools:
    @pytest.mark.parametrize("unit", list(Unit))
    def test_srm_check_matches_the_assignment_log(self, toolkit, loaded, unit):
        _, results = loaded
        result, _ = results[unit]
        out = run(toolkit, "srm_check", experiment_id=result.scenario.name)
        expected = srm_check_from_assignments(
            result.assignments, expected_treatment_share=result.scenario.treatment_share
        )
        assert out.value == expected
        assert out.output.splitlines()[0] == expected.summary()

    @pytest.mark.parametrize("metric", ["ride_completed", "fare", "wait_time"])
    def test_metric_test_matches_the_warehouse_function(self, toolkit, sql, metric):
        exp = RIDER_EXP
        out = run(toolkit, "metric_test", experiment_id=exp, metric=metric, alpha=0.1)
        expected = metric_test(sql, CATALOG.get(metric), exp, alpha=0.1)
        assert out.value == expected
        lines = out.output.splitlines()
        assert lines[0] == expected.summary()
        assert json.loads(lines[1])["p_value"] == expected.p_value

    def test_one_sided_alternative(self, toolkit):
        exp = RIDER_EXP
        two = run(toolkit, "metric_test", experiment_id=exp, metric="ride_requested").value
        one = run(
            toolkit,
            "metric_test",
            experiment_id=exp,
            metric="ride_requested",
            alternative="greater",
        ).value
        assert two.statistic > 0  # conftest's scenario lifts requests by 5%
        assert one.alternative == "greater"
        assert one.p_value == pytest.approx(two.p_value / 2, rel=1e-12)

    def test_unknown_experiment_lists_the_loaded_ones(self, toolkit):
        for name, extra in (
            ("srm_check", {}),
            ("metric_test", {"metric": "fare"}),
            ("describe_experiment", {}),
            ("daily_lift", {"metric": "fare"}),
            ("interim_check", {"metric": "fare", "through_day": 3}),
            ("power_plan", {"metric": "fare"}),
            ("data_checks", {}),
        ):
            out = run(toolkit, name, experiment_id="nope", **extra)
            assert out.is_error and out.error_type == "UnknownExperimentError"
            assert "no experiment 'nope'" in out.output and "wh-rider-5" in out.output

    def test_unknown_metric_suggests(self, toolkit):
        exp = RIDER_EXP
        out = run(toolkit, "metric_test", experiment_id=exp, metric="ride_complete")
        assert out.is_error and out.error_type == "KeyError" and "ride_completed" in out.output

    def test_bad_alpha(self, toolkit):
        exp = RIDER_EXP
        out = run(toolkit, "metric_test", experiment_id=exp, metric="fare", alpha=0.7)
        assert out.is_error and out.error_type == "invalid_arguments"


class TestAnalystTools:
    def test_describe_experiment(self, toolkit, loaded):
        _, results = loaded
        result, _ = results[Unit.DRIVER]
        out = run(toolkit, "describe_experiment", experiment_id=result.scenario.name)
        design = out.value
        assert design.unit == "driver" and design.primary_metric == "ride_completed"
        assert design.guardrail_metrics == ("wait_time", "fare")
        assert design.days_observed == design.n_days == 14 and design.complete
        assert out.output.splitlines()[0] == design.summary()

    def test_metric_test_through_day(self, toolkit, sql):
        out = run(
            toolkit, "metric_test", experiment_id=RIDER_EXP, metric="fare", through_day=6
        )
        expected = metric_test(sql, CATALOG.get("fare"), RIDER_EXP, max_day=6)
        assert out.value == expected
        full = run(toolkit, "metric_test", experiment_id=RIDER_EXP, metric="fare").value
        assert full.n_control > expected.n_control or full.n_treatment > expected.n_treatment

    def test_daily_lift(self, toolkit):
        out = run(toolkit, "daily_lift", experiment_id=RIDER_EXP, metric="ride_requested")
        trend = out.value
        assert len(trend.days) == 14 and trend.early_days == 3
        assert out.output.splitlines()[0] == trend.summary()
        short = run(
            toolkit, "daily_lift", experiment_id=RIDER_EXP, metric="ride_requested", through_day=6
        ).value
        assert len(short.days) == 7

    def test_interim_check_uses_the_information_fraction(self, toolkit, sql):
        out = run(
            toolkit,
            "interim_check",
            experiment_id=RIDER_EXP,
            metric="ride_requested",
            through_day=6,
        )
        decision = out.value
        look = decision.looks[0]
        assert look.information_fraction == pytest.approx(7 / 14)
        # The O'Brien-Fleming boundary at half the information (two-sided 0.05).
        assert look.z_boundary == pytest.approx(2.963, abs=2e-3)
        interim = metric_test(sql, CATALOG.get("ride_requested"), RIDER_EXP, max_day=6)
        assert look.z == pytest.approx(interim.statistic)
        assert decision.status in (SequentialStatus.REJECT, SequentialStatus.CONTINUE)
        crossed = abs(look.z) >= look.z_boundary
        assert (decision.status is SequentialStatus.REJECT) == crossed

    def test_interim_check_refuses_a_final_read(self, toolkit):
        out = run(
            toolkit,
            "interim_check",
            experiment_id=RIDER_EXP,
            metric="ride_requested",
            through_day=13,
        )
        assert out.is_error and "final read" in out.output


def test_output_cap_is_configurable(sql):
    small = warehouse_toolkit(sql, max_output_chars=200)
    out = small.execute(ToolCall(id="c", name="describe_schema"))
    assert out.truncated and len(out.output) < 300


# --- A scripted agent: the policy a real model would follow, written as code ----------


def _first_tool_json(request: LLMRequest) -> dict:
    """The JSON line of the most recent tool result (after its summary line)."""
    return json.loads(last_tool_results(request)[0].splitlines()[1])


def _scripted_analyst(experiment: str, metric: str) -> ScriptedLLM:
    def after_srm(request):
        srm = _first_tool_json(request)
        if srm["p_value"] < srm["threshold"]:
            return "Sample ratio mismatch: the assignment is broken, so no effect is reported."
        return tool_use(("metric_test", {"experiment_id": experiment, "metric": metric}))

    def verdict(request):
        result = _first_tool_json(request)
        return (
            f"{metric}: lift {result['relative_lift']:+.2%} "
            f"[{result['relative_ci_lower']:+.2%}, {result['relative_ci_upper']:+.2%}], "
            f"p = {result['p_value']:.2g}"
        )

    return ScriptedLLM(
        [tool_use(("srm_check", {"experiment_id": experiment})), after_srm, verdict]
    )


@pytest.mark.parametrize("example", ["referral_reward_clean", "surge_banner_srm"])
def test_scripted_agent_end_to_end(example):
    """A clean test gets an estimate covering the truth; an SRM test gets stopped."""
    scenario = load_scenario(EXAMPLES / f"{example}.yaml")
    metric = str(scenario.primary_metric)
    trace = Trace()
    with Warehouse() as wh:
        wh.load(simulate(scenario))
        with wh.sql_tool() as sql:
            llm = _scripted_analyst(scenario.name, metric)
            result = run_tool_loop(
                llm,
                f"Did {scenario.name} move {metric}?",
                registry=warehouse_toolkit(sql),
                system="You are an experimentation analyst.",
                trace=trace,
                agent="analyst",
            )

    assert result.completed and not result.errors
    tools_run = [o.call.name for o in result.outcomes]
    if example == "surge_banner_srm":
        assert tools_run == ["srm_check"]
        assert result.final_text.startswith("Sample ratio mismatch")
        assert llm.remaining == 1  # the verdict step was never needed
    else:
        assert tools_run == ["srm_check", "metric_test"]
        test = result.outcomes[-1].value
        truth = scenario.true_lift(scenario.primary_metric)
        assert test.relative_ci_lower <= truth <= test.relative_ci_upper
        assert result.final_text.startswith(f"{metric}: lift +")
        llm.assert_exhausted()
    assert len(trace.filter(kind="tool_call")) == len(tools_run)
    assert len(trace.filter(kind="llm_call")) == result.steps
