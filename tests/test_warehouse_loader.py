"""Tests for loading simulator output into the SQLite warehouse."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from expagent.simulator import SESSION_COLUMNS, Unit, load_scenario, simulate, simulate_pre_period
from expagent.warehouse import TABLES, Warehouse, build_warehouse, schema_text


def read(wh: Warehouse, sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, wh.connection, params=params)


class TestSchema:
    def test_every_table_is_created(self):
        with Warehouse() as wh:
            names = {
                r[0]
                for r in wh.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        assert names == {t.name for t in TABLES}

    def test_schema_text_documents_every_column(self):
        text = schema_text()
        for table in TABLES:
            assert f"{table.name}:" in text
            for column in table.columns:
                assert f"- {column.name} (" in text

    def test_no_ground_truth_or_latent_traits_in_the_schema(self):
        """D-023: an agent must not be able to read the answer off a table."""
        columns = {c.name for t in TABLES for c in t.columns}
        leaks = {
            "activity",
            "request_propensity",
            "speed_factor",
            "expected_decision",
            "effects",
            "relative_lift",
            "pathologies",
            "description",
            "seed",
        }
        assert not columns & leaks

    def test_sessions_columns_follow_the_simulator(self):
        sessions = next(t for t in TABLES if t.name == "sessions")
        assert set(SESSION_COLUMNS) <= set(sessions.column_names)

    def test_constraints_reject_bad_rows(self):
        with Warehouse() as wh, pytest.raises(sqlite3.IntegrityError):
            wh.connection.execute(
                "INSERT INTO assignments (experiment_id, unit_id, variant) VALUES ('e', 1, 'b')"
            )


class TestLoad:
    def test_row_counts_match_the_simulation(self, loaded):
        wh, results = loaded
        for result, pre in results.values():
            exp = result.scenario.name
            counts = read(
                wh,
                "SELECT (SELECT COUNT(*) FROM sessions WHERE experiment_id = :e) AS s,"
                " (SELECT COUNT(*) FROM assignments WHERE experiment_id = :e) AS a,"
                " (SELECT COUNT(*) FROM riders WHERE experiment_id = :e) AS r,"
                " (SELECT COUNT(*) FROM drivers WHERE experiment_id = :e) AS d,"
                " (SELECT COUNT(*) FROM pre_period_sessions WHERE experiment_id = :e) AS p",
                {"e": exp},
            ).iloc[0]
            assert counts["s"] == len(result.sessions)
            assert counts["a"] == len(result.assignments)
            assert counts["r"] == len(result.riders)
            assert counts["d"] == len(result.drivers)
            assert counts["p"] == (0 if pre is None else len(pre))

    def test_experiments_listed(self, loaded):
        wh, results = loaded
        assert wh.experiments() == sorted(r.scenario.name for r, _ in results.values())

    @pytest.mark.parametrize("unit", list(Unit))
    def test_sessions_round_trip_exactly(self, loaded, unit):
        wh, results = loaded
        result, _ = results[unit]
        stored = read(
            wh,
            "SELECT * FROM sessions WHERE experiment_id = ? ORDER BY session_id",
            (result.scenario.name,),
        )
        original = result.sessions
        for col in SESSION_COLUMNS:
            got, want = stored[col].to_numpy(), original[col].to_numpy()
            if col in ("fare", "wait_time"):
                np.testing.assert_array_equal(np.isnan(got.astype(float)), np.isnan(want))
                np.testing.assert_array_equal(got[~np.isnan(want)], want[~np.isnan(want)])
            elif col == "variant":
                assert list(got) == list(original[col].astype(str))
            else:
                np.testing.assert_array_equal(got.astype(np.int64), want.astype(np.int64))

    def test_fares_are_null_exactly_when_no_ride_completed(self, loaded):
        wh, _ = loaded
        bad = wh.connection.execute(
            "SELECT COUNT(*) FROM sessions WHERE (fare IS NULL) != (ride_completed = 0)"
            " OR (wait_time IS NULL) != (ride_completed = 0)"
        ).fetchone()[0]
        assert bad == 0

    def test_pre_period_round_trips(self, loaded):
        wh, results = loaded
        result, pre = results[Unit.RIDER]
        stored = read(
            wh,
            "SELECT day, unit_id, ride_completed, fare FROM pre_period_sessions"
            " WHERE experiment_id = ? ORDER BY session_id",
            (result.scenario.name,),
        )
        np.testing.assert_array_equal(stored["day"], pre["day"])
        np.testing.assert_array_equal(stored["unit_id"], pre["unit_id"])
        np.testing.assert_array_equal(stored["ride_completed"], pre["ride_completed"].astype(int))
        assert stored["day"].max() == -1

    def test_experiment_row_holds_the_registered_design_only(self, loaded):
        wh, results = loaded
        result, _ = results[Unit.DRIVER]
        row = read(
            wh, "SELECT * FROM experiments WHERE experiment_id = ?", (result.scenario.name,)
        ).iloc[0]
        assert row["unit"] == "driver"
        assert row["treatment_share"] == 0.5
        assert row["primary_metric"] == "ride_completed"
        assert json.loads(row["guardrail_metrics"]) == ["wait_time", "fare"]
        assert row["n_days"] == 14
        assert row["n_cities"] == 3
        assert row["hypothesis"] == result.scenario.hypothesis

    def test_city_day_assignments_carry_city_and_day(self, loaded):
        wh, results = loaded
        result, _ = results[Unit.CITY_DAY]
        stored = read(
            wh,
            "SELECT unit_id, variant, city, day FROM assignments WHERE experiment_id = ?"
            " ORDER BY unit_id",
            (result.scenario.name,),
        )
        expected = result.assignments.sort_values("unit_id").reset_index(drop=True)
        np.testing.assert_array_equal(stored["city"], expected["city"])
        np.testing.assert_array_equal(stored["day"], expected["day"])
        assert list(stored["variant"]) == list(expected["variant"].astype(str))

    def test_rider_assignments_have_null_city_and_day(self, loaded):
        wh, results = loaded
        result, _ = results[Unit.RIDER]
        nulls = wh.connection.execute(
            "SELECT COUNT(*) FROM assignments WHERE experiment_id = ?"
            " AND city IS NULL AND day IS NULL",
            (result.scenario.name,),
        ).fetchone()[0]
        assert nulls == result.scenario.marketplace.n_riders

    def test_session_arm_matches_the_assignment_log(self, loaded):
        wh, _ = loaded
        mismatched = wh.connection.execute(
            "SELECT COUNT(*) FROM sessions s JOIN assignments a"
            " ON a.experiment_id = s.experiment_id AND a.unit_id = s.unit_id"
            " WHERE a.variant != s.variant"
        ).fetchone()[0]
        assert mismatched == 0


class TestLoadErrors:
    def test_duplicate_experiment_is_rejected(self, make_scenario):
        result = simulate(make_scenario())
        with Warehouse() as wh:
            wh.load(result)
            with pytest.raises(ValueError, match="already loaded"):
                wh.load(result)
            assert wh.load(result, experiment_id="copy") == "copy"
            assert wh.experiments() == ["copy", result.scenario.name]

    def test_failed_load_leaves_the_warehouse_unchanged(self, make_scenario):
        result = simulate(make_scenario())
        bad = result.sessions.copy()
        bad.loc[bad.index[-1], "session_id"] = 0  # duplicate primary key on the last row
        broken = type(result)(
            scenario=result.scenario,
            riders=result.riders,
            drivers=result.drivers,
            assignments=result.assignments,
            sessions=bad,
        )
        with Warehouse() as wh:
            with pytest.raises(sqlite3.IntegrityError):
                wh.load(broken)
            assert wh.experiments() == []
            assert sum(wh.row_counts().values()) == 0

    def test_pre_period_from_another_population_is_rejected(self, make_scenario):
        scenario = make_scenario()
        bigger = make_scenario(
            marketplace=scenario.marketplace.model_copy(update={"n_riders": 6_000})
        )
        with Warehouse() as wh, pytest.raises(ValueError, match="same scenario"):
            wh.load(simulate(scenario), pre_period=simulate_pre_period(bigger, 7))

    def test_empty_experiment_id_is_rejected(self, make_scenario):
        with Warehouse() as wh, pytest.raises(ValueError, match="non-empty"):
            wh.load(simulate(make_scenario()), experiment_id="")

    def test_closed_warehouse_raises(self):
        wh = Warehouse()
        wh.close()
        wh.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            wh.experiments()
        with pytest.raises(RuntimeError, match="closed"):
            wh.sql_tool()


class TestStorage:
    def test_file_warehouse_persists(self, make_scenario, tmp_path):
        path = tmp_path / "warehouse.db"
        result = simulate(make_scenario())
        with Warehouse(path) as wh:
            wh.load(result)
            assert wh.path == path
        with Warehouse(path) as reopened:
            assert reopened.experiments() == [result.scenario.name]
            assert reopened.row_counts()["sessions"] == len(result.sessions)

    def test_in_memory_warehouses_are_independent(self, make_scenario):
        with Warehouse() as a, Warehouse() as b:
            a.load(simulate(make_scenario()))
            assert a.path is None
            assert a.uri != b.uri
            assert b.experiments() == []

    def test_build_warehouse_from_example_scenarios(self, make_scenario):
        examples = sorted((Path(__file__).parents[1] / "scenarios" / "examples").glob("*.yaml"))
        scenarios = [
            load_scenario(p).model_copy(update={"marketplace": make_scenario().marketplace})
            for p in examples
        ]
        city_day = make_scenario(Unit.CITY_DAY)
        with build_warehouse([*scenarios, city_day], pre_period_days=7) as wh:
            assert wh.experiments() == sorted(s.name for s in [*scenarios, city_day])
            per_exp = dict(
                wh.connection.execute(
                    "SELECT experiment_id, COUNT(*) FROM pre_period_sessions"
                    " GROUP BY experiment_id"
                ).fetchall()
            )
        assert set(per_exp) == {s.name for s in scenarios}  # no pre-period for city-day
        assert all(n > 0 for n in per_exp.values())

    def test_build_warehouse_closes_on_failure(self, make_scenario):
        scenario = make_scenario()
        with pytest.raises(ValueError, match="already loaded"):
            build_warehouse([scenario, scenario])
