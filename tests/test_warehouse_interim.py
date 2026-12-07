"""Tests for interim (as-of-day) and per-day aggregates in the warehouse."""

import pytest

from expagent.simulator import Unit, simulate
from expagent.stats import ratio_test_from_sessions
from expagent.warehouse import (
    Warehouse,
    daily_arm_moments_sql,
    default_catalog,
    fetch_arm_moments,
    fetch_daily_moments,
    fetch_design,
    metric_test,
)

CATALOG = default_catalog()


@pytest.fixture(scope="module")
def tool(loaded):
    wh, _ = loaded
    with wh.sql_tool() as t:
        yield t


@pytest.mark.parametrize("unit", list(Unit))
@pytest.mark.parametrize("max_day", [3, 7, 13])
def test_interim_test_equals_pandas_on_the_first_days(tool, loaded, unit, max_day):
    _, results = loaded
    result, _ = results[unit]
    early = result.sessions[result.sessions["day"] <= max_day]
    expected = ratio_test_from_sessions(early, "ride_completed", metric="ride_completed")
    got = metric_test(
        tool, CATALOG.get("ride_completed"), result.scenario.name, max_day=max_day
    )
    assert got.n_control == expected.n_control and got.n_treatment == expected.n_treatment
    assert got.absolute_effect == pytest.approx(expected.absolute_effect, rel=1e-9, abs=1e-12)
    assert got.p_value == pytest.approx(expected.p_value, rel=1e-7, abs=1e-12)


def test_last_day_equals_the_full_read(tool, loaded):
    _, results = loaded
    result, _ = results[Unit.RIDER]
    metric = CATALOG.get("fare")
    full = fetch_arm_moments(tool, metric, result.scenario.name)
    through = fetch_arm_moments(tool, metric, result.scenario.name, max_day=13)
    assert full == through


def test_daily_moments_cover_each_day_and_sum_to_the_sessions(tool, loaded):
    _, results = loaded
    result, _ = results[Unit.RIDER]
    metric = CATALOG.get("ride_requested")
    daily = fetch_daily_moments(tool, metric, result.scenario.name)
    assert sorted(daily) == list(range(14))
    sessions = result.sessions
    for day, arms in daily.items():
        rows = sessions[sessions["day"] == day]
        for variant, moments in arms.items():
            arm = rows[rows["variant"] == variant]
            assert moments.n_units == arm["unit_id"].nunique()
            assert moments.sum_numerator == arm["ride_requested"].sum()
            assert moments.sum_denominator == len(arm)
    first_days = fetch_daily_moments(tool, metric, result.scenario.name, max_day=2)
    assert sorted(first_days) == [0, 1, 2] and first_days[2] == daily[2]


def test_sql_shape():
    sql = daily_arm_moments_sql(CATALOG.get("wait_time"), through_day=True)
    assert "GROUP BY day, variant" in sql and "day <= :max_day" in sql


def test_negative_max_day(tool):
    with pytest.raises(ValueError, match="max_day"):
        fetch_arm_moments(tool, CATALOG.get("fare"), "wh-rider-5", max_day=-1)


class TestSnapshotLoad:
    def test_loads_only_the_observed_days(self, make_scenario):
        result = simulate(make_scenario())
        with Warehouse() as wh:
            wh.load(result, experiment_id="snap", observed_days=4)
            days = wh.connection.execute(
                "SELECT MIN(day), MAX(day), COUNT(*) FROM sessions WHERE experiment_id = 'snap'"
            ).fetchone()
            assert days[:2] == (0, 3)
            assert days[2] == int((result.sessions["day"] < 4).sum())
            n_assigned = wh.connection.execute("SELECT COUNT(*) FROM assignments").fetchone()[0]
            assert n_assigned == len(result.assignments)
            with wh.sql_tool() as sql:
                design = fetch_design(sql, "snap")
            assert design.n_days == 14 and design.days_observed == 4 and not design.complete

    @pytest.mark.parametrize("observed_days", [0, 15])
    def test_rejects_days_outside_the_plan(self, make_scenario, observed_days):
        with Warehouse() as wh, pytest.raises(ValueError, match="observed_days"):
            wh.load(simulate(make_scenario()), observed_days=observed_days)
