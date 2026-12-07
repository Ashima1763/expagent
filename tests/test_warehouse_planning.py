"""Tests for power planning from the warehouse and the data-quality checks."""

import pytest

from expagent.simulator import Unit, simulate, simulate_pre_period
from expagent.stats import mde_means, ratio_estimate, sample_size_means
from expagent.warehouse import (
    VarianceSource,
    Warehouse,
    default_catalog,
    fetch_pooled_moments,
    plan_power,
    run_data_checks,
)
from expagent.warehouse.schema import SESSIONS

CATALOG = default_catalog()


@pytest.fixture(scope="module")
def tool(loaded):
    wh, _ = loaded
    with wh.sql_tool() as t:
        yield t


class TestPlanPower:
    @pytest.mark.parametrize("metric", ["ride_requested", "ride_completed", "wait_time"])
    def test_matches_the_calculators_on_pandas_estimates(self, tool, loaded, metric):
        _, results = loaded
        result, pre = results[Unit.RIDER]
        plan = plan_power(tool, CATALOG.get(metric), result.scenario.name, relative_mde=0.03)

        definition = CATALOG.get(metric)
        per_unit = pre.groupby("unit_id")
        numerator = per_unit[definition.numerator].sum()  # NaN (no ride) counts as 0
        if definition.counts_sessions:
            denominator = per_unit.size()
        else:
            denominator = per_unit[definition.denominator].sum()
        estimate = ratio_estimate(numerator.to_numpy(float), denominator.to_numpy(float))
        assert plan.variance_source is VarianceSource.PRE_PERIOD
        assert plan.baseline == pytest.approx(estimate.ratio, rel=1e-9)
        assert plan.unit_sd == pytest.approx(estimate.unit_standard_deviation, rel=1e-7)

        expected = sample_size_means(
            estimate.unit_standard_deviation, relative_mde=0.03, baseline_mean=estimate.ratio
        )
        assert (plan.required_control, plan.required_treatment) == (
            expected.n_control,
            expected.n_treatment,
        )
        counts = result.assignments["variant"].value_counts()
        assert plan.available_control == counts["control"]
        assert plan.available_treatment == counts["treatment"]
        achievable = mde_means(
            estimate.unit_standard_deviation,
            int(counts["control"]),
            int(counts["treatment"]),
            baseline_mean=estimate.ratio,
        ).relative_mde
        assert plan.achievable_mde == pytest.approx(achievable, rel=1e-6)
        assert plan.adequately_powered == (plan.achievable_mde <= 0.03)

    def test_smaller_mde_needs_more_units(self, tool, loaded):
        _, results = loaded
        name = results[Unit.RIDER][0].scenario.name
        metric = CATALOG.get("ride_requested")
        big, small = (plan_power(tool, metric, name, relative_mde=m) for m in (0.1, 0.01))
        assert small.required_control > 50 * big.required_control
        assert big.adequately_powered and not small.adequately_powered
        assert small.summary().startswith("UNDERPOWERED")
        assert big.summary().startswith("Adequately powered")

    def test_city_day_falls_back_to_the_control_arm(self, tool, loaded):
        _, results = loaded
        result, pre = results[Unit.CITY_DAY]
        assert pre is None
        plan = plan_power(tool, CATALOG.get("ride_completed"), result.scenario.name)
        assert plan.variance_source is VarianceSource.CONTROL_ARM
        assert plan.available_control + plan.available_treatment == len(result.assignments)

    def test_pooled_moments_cover_every_pre_period_unit(self, tool, loaded):
        _, results = loaded
        result, pre = results[Unit.DRIVER]
        moments = fetch_pooled_moments(tool, CATALOG.get("ride_completed"), result.scenario.name)
        assert moments.n_units == pre["unit_id"].nunique()
        assert moments.sum_denominator == len(pre)
        assert fetch_pooled_moments(tool, CATALOG.get("fare"), "nope") is None

    def test_invalid_mde(self, tool):
        with pytest.raises(ValueError, match="relative_mde"):
            plan_power(tool, CATALOG.get("fare"), "wh-rider-5", relative_mde=0)


def _copy_session(wh: Warehouse, experiment_id: str, **changes) -> None:
    """Insert a copy of one session row with some columns changed."""
    columns = SESSIONS.column_names
    row = wh.connection.execute(
        f"SELECT {', '.join(columns)} FROM sessions WHERE experiment_id = ? "
        "AND ride_completed = 1 LIMIT 1",
        (experiment_id,),
    ).fetchone()
    values = dict(zip(columns, row, strict=True))
    values["session_id"] = 10_000_000 + len(changes)
    values.update(changes)
    placeholders = ", ".join("?" for _ in columns)
    with wh.connection:
        wh.connection.execute(
            f"INSERT INTO sessions ({', '.join(columns)}) VALUES ({placeholders})",
            [values[c] for c in columns],
        )


class TestDataChecks:
    def test_clean_data_passes(self, tool, loaded):
        _, results = loaded
        for unit, (result, _) in results.items():
            report = run_data_checks(tool, result.scenario.name)
            assert report.passed, (unit, report.failed)
            sessions = result.sessions["variant"].value_counts()
            assert report.sessions == {k: int(v) for k, v in sessions.items()}
            active = result.sessions.groupby("variant")["unit_id"].nunique()
            assert report.active == {k: int(v) for k, v in active.items()}
            assert report.days_observed == report.n_days_planned == 14
            assert report.summary().startswith("Data checks passed")

    @pytest.mark.parametrize(
        "changes, failing",
        [
            ({"variant": "flip"}, "sessions_match_assignment"),
            ({"unit_id": 99_999_999}, "sessions_have_assignment"),
            ({"day": 30}, "days_in_window"),
            ({"fare": None}, "outcomes_consistent"),
            ({"ride_requested": 0}, "outcomes_consistent"),
        ],
    )
    def test_each_corruption_is_caught(self, make_scenario, changes, failing):
        scenario = make_scenario(seed=8)
        with Warehouse() as wh:
            wh.load(simulate(scenario))
            exp = scenario.name
            if changes.get("variant") == "flip":
                assigned = wh.connection.execute(
                    "SELECT variant FROM sessions WHERE experiment_id = ? AND ride_completed = 1 "
                    "LIMIT 1",
                    (exp,),
                ).fetchone()[0]
                changes = {"variant": "treatment" if assigned == "control" else "control"}
            _copy_session(wh, exp, **changes)
            with wh.sql_tool() as sql:
                report = run_data_checks(sql, exp)
        assert not report.passed
        assert [c.name for c in report.failed] == [failing]
        assert report.failed[0].detail.startswith("1 ")
        assert report.summary().startswith(f"DATA CHECKS FAILED ({failing})")

    def test_an_empty_arm_fails(self, make_scenario):
        scenario = make_scenario(seed=9)
        with Warehouse() as wh:
            wh.load(simulate(scenario))
            with wh.connection:
                wh.connection.execute("DELETE FROM sessions WHERE variant = 'treatment'")
            with wh.sql_tool() as sql:
                report = run_data_checks(sql, scenario.name)
        assert [c.name for c in report.failed] == ["both_arms_have_data"]


def test_pre_period_is_loaded_for_planning(make_scenario):
    scenario = make_scenario(seed=10)
    with Warehouse() as wh:
        wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario, 7))
        with wh.sql_tool() as sql:
            plan = plan_power(sql, CATALOG.get("ride_completed"), scenario.name)
    assert plan.variance_source is VarianceSource.PRE_PERIOD
