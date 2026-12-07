"""Data checks an experiment must pass before anyone analyses it.

:func:`run_data_checks` runs a fixed set of read-only queries through the guarded SQL
tool and returns a :class:`DataReport`: arm sizes (assigned, active, sessions), the days
observed, and a list of named checks with what each found. The checks are the ones that
catch broken pipelines in practice: sessions logged under a different arm from the one
the unit was assigned to, sessions from units that were never assigned, days outside
the planned window, outcomes that contradict each other (a fare on a ride that wasn't
completed) and an arm with no data at all.

Sample ratio mismatch is deliberately not one of them: it is a statistical test with its
own threshold, run by the Analyst and the Critic (D-017).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from expagent.warehouse.design import fetch_design
from expagent.warehouse.sql_tool import ReadOnlySQLTool


class DataCheck(BaseModel):
    """One named check and its result."""

    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: str


class DataReport(BaseModel):
    """What the data for one experiment looks like, and whether it is usable.

    Attributes:
        experiment_id: Experiment id.
        n_days_planned: Planned length in days.
        days_observed: Days with session data.
        assigned: Units per arm in the assignment log.
        active: Units per arm with at least one session.
        sessions: Sessions per arm.
        checks: Every check, in the order run.
    """

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    n_days_planned: int = Field(gt=0)
    days_observed: int = Field(ge=0)
    assigned: dict[str, int]
    active: dict[str, int]
    sessions: dict[str, int]
    checks: tuple[DataCheck, ...]

    @property
    def passed(self) -> bool:
        """True if every check passed."""
        return all(c.passed for c in self.checks)

    @property
    def failed(self) -> tuple[DataCheck, ...]:
        """The checks that failed."""
        return tuple(c for c in self.checks if not c.passed)

    def summary(self) -> str:
        """One line for an agent's context."""
        verdict = "Data checks passed" if self.passed else "DATA CHECKS FAILED"
        failed = "" if self.passed else f" ({', '.join(c.name for c in self.failed)})"
        arms = ", ".join(
            f"{arm}: {self.assigned.get(arm, 0):,} assigned / {self.active.get(arm, 0):,} "
            f"active / {self.sessions.get(arm, 0):,} sessions"
            for arm in ("control", "treatment")
        )
        return (
            f"{verdict}{failed}: {self.experiment_id}, {self.days_observed} of "
            f"{self.n_days_planned} days; {arms}"
        )


def _per_arm(tool: ReadOnlySQLTool, sql: str, experiment_id: str) -> dict[str, int]:
    rows = tool.run(sql, {"experiment_id": experiment_id}).rows
    return {str(arm): int(n) for arm, n in rows}


def _count(tool: ReadOnlySQLTool, sql: str, experiment_id: str) -> int:
    return int(tool.run(sql, {"experiment_id": experiment_id}).rows[0][0])


_CHECKS: tuple[tuple[str, str, str], ...] = (
    (
        "sessions_match_assignment",
        "SELECT COUNT(*) FROM sessions s JOIN assignments a "
        "ON a.experiment_id = s.experiment_id AND a.unit_id = s.unit_id "
        "WHERE s.experiment_id = :experiment_id AND a.variant <> s.variant",
        "sessions logged under a different arm from their unit's assignment",
    ),
    (
        "sessions_have_assignment",
        "SELECT COUNT(*) FROM sessions s WHERE s.experiment_id = :experiment_id "
        "AND NOT EXISTS (SELECT 1 FROM assignments a WHERE a.experiment_id = s.experiment_id "
        "AND a.unit_id = s.unit_id)",
        "sessions from units missing from the assignment log",
    ),
    (
        "days_in_window",
        "SELECT COUNT(*) FROM sessions s JOIN experiments e "
        "ON e.experiment_id = s.experiment_id "
        "WHERE s.experiment_id = :experiment_id AND (s.day < 0 OR s.day >= e.n_days)",
        "sessions outside the planned days",
    ),
    (
        "outcomes_consistent",
        "SELECT COUNT(*) FROM sessions WHERE experiment_id = :experiment_id AND ("
        "(ride_completed = 1 AND ride_requested = 0) "
        "OR (ride_completed = 1 AND (fare IS NULL OR wait_time IS NULL)) "
        "OR (ride_completed = 0 AND (fare IS NOT NULL OR wait_time IS NOT NULL)) "
        "OR fare < 0 OR wait_time < 0)",
        "sessions whose outcomes contradict each other",
    ),
)


def run_data_checks(tool: ReadOnlySQLTool, experiment_id: str) -> DataReport:
    """Profile ``experiment_id`` and run every data check.

    Raises:
        UnknownExperimentError: if the experiment isn't loaded.
    """
    design = fetch_design(tool, experiment_id)
    assigned = _per_arm(
        tool,
        "SELECT variant, COUNT(*) FROM assignments WHERE experiment_id = :experiment_id "
        "GROUP BY variant",
        experiment_id,
    )
    active = _per_arm(
        tool,
        "SELECT variant, COUNT(DISTINCT unit_id) FROM sessions "
        "WHERE experiment_id = :experiment_id GROUP BY variant",
        experiment_id,
    )
    sessions = _per_arm(
        tool,
        "SELECT variant, COUNT(*) FROM sessions WHERE experiment_id = :experiment_id "
        "GROUP BY variant",
        experiment_id,
    )
    checks = []
    for name, sql, what in _CHECKS:
        bad = _count(tool, sql, experiment_id)
        detail = f"no {what}" if bad == 0 else f"{bad:,} {what}"
        checks.append(DataCheck(name=name, passed=bad == 0, detail=detail))
    empty = [arm for arm in ("control", "treatment") if sessions.get(arm, 0) == 0]
    checks.append(
        DataCheck(
            name="both_arms_have_data",
            passed=not empty,
            detail="sessions in both arms" if not empty else f"no sessions in {empty}",
        )
    )
    return DataReport(
        experiment_id=experiment_id,
        n_days_planned=design.n_days,
        days_observed=design.days_observed,
        assigned=assigned,
        active=active,
        sessions=sessions,
        checks=tuple(checks),
    )


__all__ = ["DataCheck", "DataReport", "run_data_checks"]
