"""Warehouse schema: the tables, their columns and what each column means.

The warehouse holds only what a real experimentation warehouse would: experiment
metadata, the assignment log, and session-level events (D-023). The simulator's ground
truth (configured effects, injected pathologies, the expected decision) and its latent
traits (rider activity and request propensity, driver speed) are never loaded, so an
agent that queries the warehouse can't read the answer off a table.

Every table is keyed by ``experiment_id``, so one database can hold many experiments.
Booleans are stored as ``INTEGER`` 0/1, and missing values (a fare for a session without
a completed ride) as ``NULL``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    """One column of a warehouse table.

    Attributes:
        name: Column name.
        sql_type: SQLite type with constraints, as used in ``CREATE TABLE``.
        description: What the column means, written for an analyst (or an LLM) reading
            the schema.
    """

    name: str
    sql_type: str
    description: str


@dataclass(frozen=True)
class Table:
    """A warehouse table: its columns, primary key and indexes.

    Attributes:
        name: Table name.
        description: One line on what a row is.
        columns: The columns in storage order.
        primary_key: Columns of the primary key.
        indexes: Extra indexes, each a tuple of column names.
    """

    name: str
    description: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    indexes: tuple[tuple[str, ...], ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        """Column names in storage order."""
        return tuple(c.name for c in self.columns)

    def ddl(self) -> list[str]:
        """``CREATE TABLE`` and ``CREATE INDEX`` statements (idempotent)."""
        cols = ",\n    ".join(f"{c.name} {c.sql_type}" for c in self.columns)
        pk = ", ".join(self.primary_key)
        statements = [
            f"CREATE TABLE IF NOT EXISTS {self.name} (\n    {cols},\n    PRIMARY KEY ({pk})\n)"
        ]
        for idx in self.indexes:
            statements.append(
                f"CREATE INDEX IF NOT EXISTS idx_{self.name}_{'_'.join(idx)} "
                f"ON {self.name} ({', '.join(idx)})"
            )
        return statements

    def describe(self) -> str:
        """A compact, human- and LLM-readable description of the table."""
        lines = [f"{self.name}: {self.description}"]
        lines += [f"  - {c.name} ({c.sql_type.split()[0]}): {c.description}" for c in self.columns]
        return "\n".join(lines)


_EXPERIMENT_ID = Column("experiment_id", "TEXT NOT NULL", "Experiment the row belongs to.")
_VARIANT = Column(
    "variant",
    "TEXT NOT NULL CHECK (variant IN ('control', 'treatment'))",
    "Arm: 'control' or 'treatment'.",
)
_BOOL = "INTEGER NOT NULL CHECK ({name} IN (0, 1))"


def _session_columns(with_variant: bool) -> tuple[Column, ...]:
    cols = [
        _EXPERIMENT_ID,
        Column("session_id", "INTEGER NOT NULL", "Session id, unique within the experiment."),
        Column(
            "day",
            "INTEGER NOT NULL",
            "Day of the experiment: 0 is the first day (negative in the pre-period).",
        ),
        Column(
            "weekday",
            "INTEGER NOT NULL CHECK (weekday BETWEEN 0 AND 6)",
            "Day of week, 0 = Monday (day 0 is always a Monday).",
        ),
        Column("city", "INTEGER NOT NULL", "City id."),
        Column("rider_id", "INTEGER NOT NULL", "Rider who opened the app."),
        Column("driver_id", "INTEGER NOT NULL", "Driver matched to the session."),
        Column(
            "unit_id",
            "INTEGER NOT NULL",
            "Randomization unit of the session (rider_id, driver_id or city-day id, "
            "depending on experiments.unit).",
        ),
    ]
    if with_variant:
        cols.append(_VARIANT)
    cols += [
        Column(
            "ride_requested",
            _BOOL.format(name="ride_requested"),
            "1 if the session requested a ride.",
        ),
        Column(
            "ride_completed",
            _BOOL.format(name="ride_completed"),
            "1 if the session ended in a completed ride.",
        ),
        Column("fare", "REAL", "Fare in INR; NULL unless the ride was completed."),
        Column(
            "wait_time",
            "REAL",
            "Minutes from request to pickup; NULL unless the ride was completed.",
        ),
    ]
    return tuple(cols)


EXPERIMENTS = Table(
    name="experiments",
    description="One row per experiment: its design as registered before launch.",
    columns=(
        _EXPERIMENT_ID,
        Column("hypothesis", "TEXT NOT NULL", "The hypothesis being tested."),
        Column(
            "unit",
            "TEXT NOT NULL CHECK (unit IN ('rider', 'driver', 'city_day'))",
            "Unit of randomization: 'rider', 'driver' or 'city_day' (switchback).",
        ),
        Column(
            "treatment_share",
            "REAL NOT NULL CHECK (treatment_share > 0 AND treatment_share < 1)",
            "Planned share of units in treatment.",
        ),
        Column("primary_metric", "TEXT NOT NULL", "Primary metric (a metric catalog name)."),
        Column(
            "guardrail_metrics",
            "TEXT NOT NULL",
            "Guardrail metrics as a JSON array of metric catalog names.",
        ),
        Column("n_days", "INTEGER NOT NULL CHECK (n_days > 0)", "Planned length in days."),
        Column(
            "n_cities", "INTEGER NOT NULL CHECK (n_cities > 0)", "Number of cities in the test."
        ),
    ),
    primary_key=("experiment_id",),
)

RIDERS = Table(
    name="riders",
    description="One row per rider in the experiment's marketplace.",
    columns=(
        _EXPERIMENT_ID,
        Column("rider_id", "INTEGER NOT NULL", "Rider id."),
        Column("city", "INTEGER NOT NULL", "Home city id."),
    ),
    primary_key=("experiment_id", "rider_id"),
)

DRIVERS = Table(
    name="drivers",
    description="One row per driver in the experiment's marketplace.",
    columns=(
        _EXPERIMENT_ID,
        Column("driver_id", "INTEGER NOT NULL", "Driver id."),
        Column("city", "INTEGER NOT NULL", "City id the driver works in."),
    ),
    primary_key=("experiment_id", "driver_id"),
)

ASSIGNMENTS = Table(
    name="assignments",
    description=(
        "Assignment log: one row per randomization unit and the arm it was bucketed into, "
        "including units that never opened the app."
    ),
    columns=(
        _EXPERIMENT_ID,
        Column("unit_id", "INTEGER NOT NULL", "Randomization unit id."),
        _VARIANT,
        Column("city", "INTEGER", "City of a city-day unit; NULL for rider and driver units."),
        Column("day", "INTEGER", "Day of a city-day unit; NULL for rider and driver units."),
    ),
    primary_key=("experiment_id", "unit_id"),
)

SESSIONS = Table(
    name="sessions",
    description="One row per app session during the experiment.",
    columns=_session_columns(with_variant=True),
    primary_key=("experiment_id", "session_id"),
    indexes=(("experiment_id", "unit_id"), ("experiment_id", "day")),
)

PRE_PERIOD_SESSIONS = Table(
    name="pre_period_sessions",
    description=(
        "One row per app session in the days before the experiment (nobody treated); "
        "unit_id matches the experiment's rider or driver units, for CUPED."
    ),
    columns=_session_columns(with_variant=False),
    primary_key=("experiment_id", "session_id"),
    indexes=(("experiment_id", "unit_id"),),
)

#: Every warehouse table, in load order.
TABLES: tuple[Table, ...] = (
    EXPERIMENTS,
    RIDERS,
    DRIVERS,
    ASSIGNMENTS,
    SESSIONS,
    PRE_PERIOD_SESSIONS,
)

#: Session columns a metric definition may aggregate (numerators and denominators).
METRIC_COLUMNS: frozenset[str] = frozenset(
    {"ride_requested", "ride_completed", "fare", "wait_time"}
)


def schema_text() -> str:
    """Describe every table and column, for a prompt or a README."""
    return "\n\n".join(t.describe() for t in TABLES)


__all__ = [
    "ASSIGNMENTS",
    "DRIVERS",
    "EXPERIMENTS",
    "METRIC_COLUMNS",
    "PRE_PERIOD_SESSIONS",
    "RIDERS",
    "SESSIONS",
    "TABLES",
    "Column",
    "Table",
    "schema_text",
]
