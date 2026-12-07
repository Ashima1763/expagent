"""Load simulator output into a SQLite warehouse.

A :class:`Warehouse` owns one writable SQLite connection. Simulated experiments are
loaded into it with :meth:`Warehouse.load`, and agents read it through a separate,
read-only :class:`~expagent.warehouse.sql_tool.ReadOnlySQLTool` from
:meth:`Warehouse.sql_tool`. The warehouse can live in a file or in memory; an in-memory
warehouse is a named shared-cache database, so the read-only tool can open its own
connection to the same data.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import pandas as pd

from expagent.simulator import (
    ExperimentScenario,
    SimulationResult,
    Unit,
    simulate,
    simulate_pre_period,
)
from expagent.warehouse.schema import (
    ASSIGNMENTS,
    DRIVERS,
    EXPERIMENTS,
    PRE_PERIOD_SESSIONS,
    RIDERS,
    SESSIONS,
    TABLES,
    Table,
    schema_text,
)
from expagent.warehouse.sql_tool import ReadOnlySQLTool, SQLGuardrails

_BOOLEAN_COLUMNS = ("ride_requested", "ride_completed")


def _records(frame: pd.DataFrame, columns: Sequence[str]) -> Iterable[tuple[Any, ...]]:
    """Rows of ``frame[columns]`` as tuples of plain Python values (NaN becomes None)."""
    values = []
    for name in columns:
        col = frame[name]
        if name in _BOOLEAN_COLUMNS:
            col = col.astype("int64")
        elif isinstance(col.dtype, pd.CategoricalDtype):
            col = col.astype(str)
        if col.isna().any():
            col = col.astype(object).where(col.notna(), None)
        values.append(col.tolist())
    return zip(*values, strict=True)


class Warehouse:
    """A SQLite warehouse of simulated experiments.

    Example::

        with Warehouse() as wh:
            wh.load(simulate(scenario), pre_period=simulate_pre_period(scenario))
            tool = wh.sql_tool()
            tool.run("SELECT variant, COUNT(*) FROM assignments GROUP BY variant")

    Args:
        path: Database file to create or open. ``None`` (the default) keeps the
            warehouse in memory for as long as this object is open.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            self._uri = f"file:expagent-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._path: Path | None = None
        else:
            self._path = Path(path)
            self._uri = self._path.resolve().as_uri()
        self._conn: sqlite3.Connection | None = sqlite3.connect(self._uri, uri=True)
        with self._conn:
            for table in TABLES:
                for statement in table.ddl():
                    self._conn.execute(statement)

    # -- lifecycle -------------------------------------------------------------------

    @property
    def path(self) -> Path | None:
        """The database file, or ``None`` for an in-memory warehouse."""
        return self._path

    @property
    def uri(self) -> str:
        """SQLite URI of the database (pass ``uri=True`` to ``sqlite3.connect``)."""
        return self._uri

    @property
    def connection(self) -> sqlite3.Connection:
        """The writable connection. Agents should use :meth:`sql_tool` instead."""
        if self._conn is None:
            raise RuntimeError("the warehouse is closed")
        return self._conn

    def close(self) -> None:
        """Close the connection. An in-memory warehouse is discarded once every
        connection to it, including read-only tools, is closed."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Warehouse:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- loading ---------------------------------------------------------------------

    def experiments(self) -> list[str]:
        """Ids of the experiments loaded so far, sorted."""
        rows = self.connection.execute(
            "SELECT experiment_id FROM experiments ORDER BY experiment_id"
        ).fetchall()
        return [r[0] for r in rows]

    def load(
        self,
        result: SimulationResult,
        *,
        pre_period: pd.DataFrame | None = None,
        experiment_id: str | None = None,
        observed_days: int | None = None,
    ) -> str:
        """Load one simulated experiment (and optionally its pre-period).

        Only observable data is loaded: the registered design, riders and drivers with
        their cities, the assignment log and sessions. Ground truth and latent traits
        stay in Python (D-023). The load is a single transaction, so a failure leaves
        the warehouse unchanged.

        Args:
            result: Output of :func:`expagent.simulator.simulate`.
            pre_period: Output of :func:`expagent.simulator.simulate_pre_period` for the
                same scenario, loaded into ``pre_period_sessions``.
            experiment_id: Id to store the experiment under; defaults to the scenario
                name.
            observed_days: Load only the sessions of the first ``observed_days`` days, a
                snapshot of a test that is still running. The registered design keeps
                its planned length, so readers can tell the read is an interim one.

        Returns:
            The experiment id.

        Raises:
            ValueError: if the id is already loaded, the pre-period doesn't match the
                experiment's riders, or ``observed_days`` is outside 1..n_days.
        """
        scenario = result.scenario
        exp_id = experiment_id if experiment_id is not None else scenario.name
        if not exp_id:
            raise ValueError("experiment_id must be a non-empty string")
        if exp_id in self.experiments():
            raise ValueError(f"experiment {exp_id!r} is already loaded")
        if pre_period is not None:
            unknown = set(pre_period["rider_id"]) - set(result.riders["rider_id"])
            if unknown:
                raise ValueError(
                    "pre_period has riders that aren't in the experiment; simulate it "
                    "from the same scenario"
                )

        m = scenario.marketplace
        sessions = result.sessions
        if observed_days is not None:
            if not 1 <= observed_days <= m.n_days:
                raise ValueError(f"observed_days must be in 1..{m.n_days}, got {observed_days}")
            sessions = sessions[sessions["day"] < observed_days]
        experiment = pd.DataFrame(
            {
                "experiment_id": [exp_id],
                "hypothesis": [scenario.hypothesis],
                "unit": [str(scenario.unit)],
                "treatment_share": [scenario.treatment_share],
                "primary_metric": [str(scenario.primary_metric)],
                "guardrail_metrics": [json.dumps([str(g) for g in scenario.guardrail_metrics])],
                "n_days": [m.n_days],
                "n_cities": [m.n_cities],
            }
        )
        assignments = result.assignments.copy()
        for col in ("city", "day"):
            if col not in assignments:
                assignments[col] = None

        frames: list[tuple[Table, pd.DataFrame]] = [
            (EXPERIMENTS, experiment),
            (RIDERS, result.riders),
            (DRIVERS, result.drivers),
            (ASSIGNMENTS, assignments),
            (SESSIONS, sessions),
        ]
        if pre_period is not None:
            frames.append((PRE_PERIOD_SESSIONS, pre_period))

        conn = self.connection
        with conn:  # one transaction: commit on success, roll back on error
            for table, frame in frames:
                self._insert(conn, table, frame.assign(experiment_id=exp_id))
        return exp_id

    @staticmethod
    def _insert(conn: sqlite3.Connection, table: Table, frame: pd.DataFrame) -> None:
        columns = table.column_names
        placeholders = ", ".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {table.name} ({', '.join(columns)}) VALUES ({placeholders})",
            _records(frame, columns),
        )

    # -- reading ---------------------------------------------------------------------

    def row_counts(self) -> dict[str, int]:
        """Number of rows in every table."""
        conn = self.connection
        return {
            t.name: int(conn.execute(f"SELECT COUNT(*) FROM {t.name}").fetchone()[0])
            for t in TABLES
        }

    def schema_text(self) -> str:
        """Every table and column with its meaning, for an agent's prompt."""
        return schema_text()

    def sql_tool(self, guardrails: SQLGuardrails | None = None) -> ReadOnlySQLTool:
        """A read-only SQL tool on this warehouse, with its own connection."""
        if self._conn is None:
            raise RuntimeError("the warehouse is closed")
        if self._path is not None:  # a file: open it with SQLite's own read-only mode too
            return ReadOnlySQLTool(self._path, guardrails=guardrails)
        return ReadOnlySQLTool(self._uri, uri=True, guardrails=guardrails)


def build_warehouse(
    scenarios: Iterable[ExperimentScenario],
    *,
    path: str | Path | None = None,
    pre_period_days: int | None = None,
) -> Warehouse:
    """Simulate each scenario and load it into a new warehouse.

    Args:
        scenarios: Scenarios to simulate; each is stored under its name.
        path: Database file, or ``None`` for an in-memory warehouse.
        pre_period_days: Also simulate and load this many pre-period days for every
            rider- or driver-randomized scenario (city-day designs have none). ``None``
            loads no pre-period.

    Returns:
        The open warehouse; the caller closes it.
    """
    warehouse = Warehouse(path)
    try:
        for scenario in scenarios:
            pre = None
            if pre_period_days is not None and scenario.unit is not Unit.CITY_DAY:
                pre = simulate_pre_period(scenario, pre_period_days)
            warehouse.load(simulate(scenario), pre_period=pre)
    except Exception:
        warehouse.close()
        raise
    return warehouse


__all__ = ["Warehouse", "build_warehouse"]
