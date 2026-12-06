"""Tests for the read-only SQL tool and its guardrails.

Each safety layer is tested on its own: the static check, SQLite's read-only modes and
the authorizer, so a gap in one layer can't hide behind another.
"""

import sqlite3

import pandas as pd
import pytest

from expagent.warehouse import (
    QueryError,
    QueryResult,
    QueryTimeoutError,
    ReadOnlySQLTool,
    SQLGuardrails,
    UnsafeQueryError,
    Warehouse,
    check_select,
)

FOREVER = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
)


@pytest.fixture(scope="module")
def tool(loaded):
    wh, _ = loaded
    with wh.sql_tool(SQLGuardrails(max_rows=100, timeout_s=0.5)) as t:
        yield t


def sessions_count(wh: Warehouse) -> int:
    return wh.connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]


class TestStaticCheck:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1",
            "select * from sessions",
            "  SELECT 1;  ",
            "SELECT 1;;",
            "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
            "SELECT 'DROP TABLE sessions; DELETE' AS note",
            "SELECT 1 -- ; DELETE FROM sessions",
            "SELECT /* INSERT; UPDATE */ 2",
            'SELECT "delete" FROM (SELECT 1 AS "delete")',
            "SELECT replace('a-b', '-', '_')",
            "SELECT created_at, updated_by FROM t",
            "SELECT 'it''s; fine'",
        ],
    )
    def test_accepts_read_only_queries(self, sql):
        assert check_select(sql) == sql.strip().rstrip(";").rstrip()

    @pytest.mark.parametrize(
        ("sql", "match"),
        [
            ("", "empty"),
            ("   ", "empty"),
            ("DELETE FROM sessions", "start with SELECT or WITH"),
            ("drop table sessions", "start with SELECT or WITH"),
            ("PRAGMA table_info(sessions)", "start with SELECT or WITH"),
            ("ATTACH DATABASE 'x.db' AS x", "start with SELECT or WITH"),
            ("-- just a comment", "not nothing"),
            ("SELECT 1; DELETE FROM sessions", "one statement"),
            ("SELECT 1; SELECT 2", "one statement"),
            ("WITH t AS (SELECT 1) DELETE FROM sessions", "DELETE is not allowed"),
            ("WITH t AS (SELECT 1) INSERT OR REPLACE INTO x SELECT * FROM t", "INSERT"),
            ("SELECT * FROM sessions WHERE 1 = 1 UNION SELECT 1 /* */ ; VACUUM", "one statement"),
        ],
    )
    def test_rejects_anything_else(self, sql, match):
        with pytest.raises(UnsafeQueryError, match=match):
            check_select(sql)

    def test_length_cap(self):
        with pytest.raises(UnsafeQueryError, match="limit is 10"):
            check_select("SELECT 12345678", max_chars=10)

    def test_unterminated_string_cannot_hide_a_statement(self):
        # The open quote swallows the rest, so there's no second statement to run.
        assert check_select("SELECT 'abc; DROP TABLE x") == "SELECT 'abc; DROP TABLE x"


class TestEngineLayers:
    """Bypass the static check and talk to the tool's connection directly."""

    @pytest.mark.parametrize(
        "statement",
        [
            "DELETE FROM sessions",
            "UPDATE sessions SET fare = 0",
            "INSERT INTO experiments (experiment_id) VALUES ('x')",
            "DROP TABLE sessions",
            "CREATE TABLE t (x)",
            "ATTACH DATABASE ':memory:' AS other",
            "PRAGMA query_only = OFF",
            "SELECT load_extension('x')",
        ],
    )
    def test_authorizer_denies_writes_and_admin(self, loaded, statement):
        wh, _ = loaded
        before = sessions_count(wh)
        with wh.sql_tool() as t:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                t._conn.execute(statement)
        assert sessions_count(wh) == before

    def test_query_only_blocks_writes_without_the_authorizer(self, loaded):
        wh, _ = loaded
        with wh.sql_tool() as t:
            t._conn.set_authorizer(None)
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                t._conn.execute("DELETE FROM sessions")

    def test_file_is_opened_read_only(self, tmp_path, make_scenario):
        from expagent.simulator import simulate

        path = tmp_path / "wh.db"
        with Warehouse(path) as wh:
            wh.load(simulate(make_scenario()))
            with wh.sql_tool() as t:
                t._conn.set_authorizer(None)
                t._conn.execute("PRAGMA query_only = OFF")
                with pytest.raises(sqlite3.OperationalError, match="readonly"):
                    t._conn.execute("DELETE FROM sessions")
            assert wh.row_counts()["sessions"] > 0

    def test_run_maps_engine_refusals_to_unsafe_query(self, tool):
        # The static check passes (SELECT ...), but the authorizer refuses the function.
        with pytest.raises(UnsafeQueryError, match="not authorized"):
            tool.run("SELECT load_extension('evil')")


class TestRun:
    def test_returns_columns_and_rows(self, tool):
        result = tool.run(
            "SELECT variant, COUNT(*) AS n FROM assignments"
            " WHERE experiment_id = :e GROUP BY variant ORDER BY variant",
            {"e": "wh-rider-5"},
        )
        assert isinstance(result, QueryResult)
        assert result.columns == ["variant", "n"]
        assert [r[0] for r in result.rows] == ["control", "treatment"]
        assert sum(r[1] for r in result.rows) == 3_000
        assert not result.truncated
        assert result.elapsed_ms >= 0
        assert result.sql.startswith("SELECT variant")

    def test_positional_params(self, tool):
        result = tool.run("SELECT ? + ?", (2, 3))
        assert result.rows == [[5]]

    def test_matches_pandas(self, loaded, tool):
        wh, _ = loaded
        sql = (
            "SELECT day, SUM(ride_completed) AS rides FROM sessions"
            " WHERE experiment_id = 'wh-driver-5' GROUP BY day ORDER BY day"
        )
        pd.testing.assert_frame_equal(
            tool.query_frame(sql), pd.read_sql_query(sql, wh.connection)
        )

    def test_row_limit_truncates(self, tool):
        result = tool.run("SELECT session_id FROM sessions")
        assert result.n_rows == 100
        assert result.truncated

    def test_exact_limit_is_not_truncated(self, tool):
        result = tool.run(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100)"
            " SELECT x FROM c"
        )
        assert result.n_rows == 100
        assert not result.truncated

    def test_per_query_limit(self, tool):
        result = tool.run("SELECT session_id FROM sessions", max_rows=5)
        assert result.n_rows == 5 and result.truncated

    @pytest.mark.parametrize("max_rows", [0, 101])
    def test_per_query_limit_cannot_exceed_the_guardrail(self, tool, max_rows):
        with pytest.raises(ValueError, match="between 1 and 100"):
            tool.run("SELECT 1", max_rows=max_rows)

    def test_query_frame_refuses_truncated_results(self, tool):
        with pytest.raises(QueryError, match="aggregate in SQL"):
            tool.query_frame("SELECT session_id FROM sessions")

    def test_timeout_interrupts_a_runaway_query(self, tool):
        with pytest.raises(QueryTimeoutError, match="longer than 0.5s"):
            tool.run(FOREVER)
        # The tool keeps working after an interrupted query.
        assert tool.run("SELECT 1").rows == [[1]]

    def test_sql_errors_are_reported(self, tool):
        with pytest.raises(QueryError, match="no such table"):
            tool.run("SELECT * FROM nope")
        with pytest.raises(QueryError, match="no such column"):
            tool.run("SELECT nope FROM sessions")
        with pytest.raises(QueryError, match="syntax error"):
            tool.run("SELECT FROM WHERE")

    def test_unsafe_sql_is_rejected_before_running(self, loaded, tool):
        wh, _ = loaded
        before = sessions_count(wh)
        with pytest.raises(UnsafeQueryError):
            tool.run("SELECT 1; DELETE FROM sessions")
        assert sessions_count(wh) == before

    def test_null_and_text_rendering(self, tool):
        result = tool.run("SELECT NULL AS a, 'x' AS b UNION ALL SELECT 1, 'y'")
        text = result.to_text()
        assert text.splitlines()[0] == "a | b"
        assert "NULL | x" in text
        assert text.endswith("(2 rows)")

    def test_text_notes_truncation(self, tool):
        text = tool.run("SELECT session_id FROM sessions").to_text(max_rows=3)
        assert text.endswith("(100 rows, first 3 shown, truncated by the row limit)")

    def test_warehouse_can_still_load_while_a_tool_is_open(self, make_scenario):
        from expagent.simulator import simulate

        with Warehouse() as wh, wh.sql_tool() as t:
            wh.load(simulate(make_scenario()))
            assert t.run("SELECT COUNT(*) FROM experiments").rows == [[1]]
            wh.load(simulate(make_scenario(seed=6)))
            assert t.run("SELECT COUNT(*) FROM experiments").rows == [[2]]


class TestLifecycle:
    def test_missing_file(self, tmp_path):
        with pytest.raises(QueryError, match="not found"):
            ReadOnlySQLTool(tmp_path / "missing.db")

    def test_closed_tool(self, loaded):
        wh, _ = loaded
        t = wh.sql_tool()
        t.close()
        t.close()
        with pytest.raises(QueryError, match="closed"):
            t.run("SELECT 1")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_rows": 0},
            {"timeout_s": 0},
            {"max_sql_chars": 0},
            {"progress_interval": 0},
        ],
    )
    def test_guardrail_validation(self, kwargs):
        with pytest.raises(ValueError):
            SQLGuardrails(**kwargs)
