"""Tests that catalog SQL reproduces the pandas analysis path exactly.

The stats toolkit was validated on pandas roll-ups (Days 4–7). Here the same numbers
have to come out of the warehouse: per-unit totals row for row, and the delta-method test
from two aggregate rows equal to the test on raw session rows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from expagent.simulator import Unit, load_scenario, simulate
from expagent.stats import ratio_test_from_sessions, srm_check, unit_totals
from expagent.warehouse import (
    QueryError,
    SQLGuardrails,
    Warehouse,
    arm_moments_sql,
    check_select,
    default_catalog,
    fetch_arm_moments,
    metric_test,
    unit_totals_sql,
)

CATALOG = default_catalog()
METRICS = CATALOG.names
EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"


@pytest.fixture(scope="module")
def tool(loaded):
    wh, _ = loaded
    with wh.sql_tool(SQLGuardrails(max_rows=10_000)) as t:
        yield t


def pandas_args(name: str) -> tuple[str, str | None]:
    m = CATALOG.get(name)
    return m.numerator, (None if m.counts_sessions else m.denominator)


class TestSQLText:
    def test_unit_totals_sql_is_parameterised(self):
        sql = unit_totals_sql(CATALOG.get("fare"))
        assert ":experiment_id" in sql
        assert "SUM(COALESCE(fare, 0)) AS numerator" in sql
        assert "SUM(COALESCE(ride_completed, 0)) AS denominator" in sql

    def test_session_denominator_counts_rows(self):
        assert "COUNT(*) AS denominator" in unit_totals_sql(CATALOG.get("ride_requested"))

    def test_pre_period_has_no_variant(self):
        sql = unit_totals_sql(CATALOG.get("ride_completed"), table="pre_period_sessions")
        assert "variant" not in sql
        assert "FROM pre_period_sessions" in sql

    def test_unknown_table(self):
        with pytest.raises(ValueError, match="table must be one of"):
            unit_totals_sql(CATALOG.get("fare"), table="riders")

    @pytest.mark.parametrize("name", METRICS)
    def test_generated_sql_passes_the_guardrails(self, name):
        metric = CATALOG.get(name)
        for sql in (unit_totals_sql(metric), arm_moments_sql(metric)):
            assert check_select(sql)


class TestAgreesWithPandas:
    @pytest.mark.parametrize("unit", list(Unit))
    @pytest.mark.parametrize("name", METRICS)
    def test_unit_totals(self, loaded, unit, name):
        wh, results = loaded
        result, _ = results[unit]
        sql = unit_totals_sql(CATALOG.get(name))
        got = pd.read_sql_query(sql, wh.connection, params={"experiment_id": result.scenario.name})
        want = unit_totals(result.sessions, *pandas_args(name))
        assert list(got["unit_id"]) == list(want["unit_id"])
        assert list(got["variant"]) == list(want["variant"])
        np.testing.assert_allclose(got["numerator"], want["numerator"], rtol=1e-12)
        np.testing.assert_allclose(got["denominator"], want["denominator"], rtol=1e-12)

    def test_pre_period_unit_totals(self, loaded):
        wh, results = loaded
        result, pre = results[Unit.RIDER]
        sql = unit_totals_sql(CATALOG.get("ride_completed"), table="pre_period_sessions")
        got = pd.read_sql_query(sql, wh.connection, params={"experiment_id": result.scenario.name})
        want = pre.groupby("unit_id")["ride_completed"].agg(["sum", "size"]).reset_index()
        np.testing.assert_array_equal(got["unit_id"], want["unit_id"])
        np.testing.assert_array_equal(got["numerator"], want["sum"])
        np.testing.assert_array_equal(got["denominator"], want["size"])

    @pytest.mark.parametrize("unit", list(Unit))
    @pytest.mark.parametrize("name", METRICS)
    def test_metric_test_matches_session_level_test(self, loaded, tool, unit, name):
        _, results = loaded
        result, _ = results[unit]
        got = metric_test(tool, CATALOG.get(name), result.scenario.name)
        want = ratio_test_from_sessions(result.sessions, *pandas_args(name))
        assert got.metric == name
        assert (got.n_control, got.n_treatment) == (want.n_control, want.n_treatment)
        for field in ("control_estimate", "treatment_estimate", "absolute_effect"):
            assert getattr(got, field) == pytest.approx(getattr(want, field), rel=1e-10)
        for field in ("standard_error", "statistic", "p_value", "relative_lift"):
            assert getattr(got, field) == pytest.approx(getattr(want, field), rel=1e-7)

    def test_one_sided_and_alpha_pass_through(self, loaded, tool):
        _, results = loaded
        result, _ = results[Unit.RIDER]
        metric = CATALOG.get("ride_completed")
        got = metric_test(tool, metric, result.scenario.name, alpha=0.1, alternative="greater")
        want = ratio_test_from_sessions(
            result.sessions, "ride_completed", alpha=0.1, alternative="greater"
        )
        assert got.alpha == 0.1
        assert got.ci_upper == float("inf")
        assert got.p_value == pytest.approx(want.p_value, rel=1e-7)

    def test_moments_come_back_in_two_rows(self, loaded, tool):
        _, results = loaded
        result, _ = results[Unit.RIDER]
        moments = fetch_arm_moments(tool, CATALOG.get("fare"), result.scenario.name)
        assert set(moments) == {"control", "treatment"}
        assert sum(m.n_units for m in moments.values()) == result.sessions["unit_id"].nunique()

    def test_unknown_experiment(self, tool):
        with pytest.raises(QueryError, match="no sessions in arm"):
            metric_test(tool, CATALOG.get("fare"), "no-such-experiment")


class TestEndToEnd:
    def test_srm_check_from_the_assignment_log(self):
        """The SRM example is flagged from a SQL count; the clean one is not."""
        verdicts = {}
        with Warehouse() as wh:
            for path in sorted(EXAMPLES.glob("*.yaml")):
                scenario = load_scenario(path)
                wh.load(simulate(scenario))
            with wh.sql_tool() as tool:
                for exp in wh.experiments():
                    counts = dict(
                        tool.run(
                            "SELECT variant, COUNT(*) FROM assignments"
                            " WHERE experiment_id = ? GROUP BY variant",
                            (exp,),
                        ).rows
                    )
                    share = tool.run(
                        "SELECT treatment_share FROM experiments WHERE experiment_id = ?",
                        (exp,),
                    ).rows[0][0]
                    verdicts[exp] = srm_check(
                        counts["control"], counts["treatment"], expected_treatment_share=share
                    ).mismatch
        assert verdicts["surge_banner_srm"] is True
        assert verdicts["referral_reward_clean"] is False

    def test_clean_example_through_the_warehouse(self):
        """The clean example's primary metric, read through SQL, is significant and its
        interval covers the 4% ground truth."""
        scenario = load_scenario(EXAMPLES / "referral_reward_clean.yaml")
        with Warehouse() as wh:
            wh.load(simulate(scenario))
            with wh.sql_tool() as tool:
                result = metric_test(
                    tool, CATALOG.get(str(scenario.primary_metric)), scenario.name
                )
        truth = scenario.true_lift(scenario.primary_metric)
        assert result.significant
        assert result.relative_ci_lower <= truth <= result.relative_ci_upper
