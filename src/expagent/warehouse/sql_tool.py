"""A read-only SQL tool with guardrails, for agents that query the warehouse.

An LLM writes the SQL, so the tool assumes nothing about it. Safety comes from several
independent layers (D-025), any one of which blocks a write:

1. **Static check** (:func:`check_select`): one statement, starting with ``SELECT`` or
   ``WITH``, under a length cap, with no write or admin keywords outside strings and
   comments. This gives the agent a clear error message it can act on.
2. **Read-only connection**: file databases are opened with SQLite's ``mode=ro``, and
   every connection runs with ``PRAGMA query_only = ON``.
3. **Authorizer**: SQLite asks a callback before compiling each operation, and the tool
   allows only reads, ``SELECT`` and (recursive) CTEs and functions other than
   ``load_extension``. This is enforced by the engine itself, so it holds even if the
   static check misses a trick.

Resource limits: results stop at ``max_rows`` rows (and say they were truncated), and a
progress handler interrupts any query that runs past ``timeout_s`` seconds.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class SQLToolError(Exception):
    """Base class for errors raised by :class:`ReadOnlySQLTool`."""


class UnsafeQueryError(SQLToolError, ValueError):
    """The SQL isn't a single read-only ``SELECT`` statement."""


class QueryTimeoutError(SQLToolError, TimeoutError):
    """The query ran longer than the tool's timeout and was interrupted."""


class QueryError(SQLToolError):
    """SQLite rejected or failed the query (syntax error, unknown table, ...)."""


@dataclass(frozen=True)
class SQLGuardrails:
    """Limits the tool enforces on every query.

    Attributes:
        max_rows: Most rows returned by one query; more are cut off and the result is
            marked ``truncated``.
        timeout_s: Wall-clock budget per query, in seconds.
        max_sql_chars: Longest SQL text accepted.
        progress_interval: SQLite virtual-machine instructions between timeout checks.
    """

    max_rows: int = 1_000
    timeout_s: float = 5.0
    max_sql_chars: int = 20_000
    progress_interval: int = 10_000

    def __post_init__(self) -> None:
        if self.max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {self.max_rows}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {self.timeout_s}")
        if self.max_sql_chars < 1:
            raise ValueError(f"max_sql_chars must be >= 1, got {self.max_sql_chars}")
        if self.progress_interval < 1:
            raise ValueError(f"progress_interval must be >= 1, got {self.progress_interval}")


class QueryResult(BaseModel):
    """Rows returned by one query, with what the guardrails did to it.

    Attributes:
        sql: The SQL that ran.
        columns: Column names, in order.
        rows: The rows (at most ``max_rows``), as lists of plain Python values.
        truncated: True if the query produced more rows than were returned.
        elapsed_ms: Time to run the query and fetch the rows.
    """

    model_config = ConfigDict(frozen=True)

    sql: str
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    elapsed_ms: float = Field(ge=0)

    @property
    def n_rows(self) -> int:
        """Number of rows returned."""
        return len(self.rows)

    def to_frame(self) -> pd.DataFrame:
        """The rows as a DataFrame."""
        return pd.DataFrame(self.rows, columns=self.columns)

    def to_text(self, max_rows: int = 20) -> str:
        """A plain-text table of the first ``max_rows`` rows, for an agent's context."""
        shown = self.rows[:max_rows]
        lines = [" | ".join(self.columns)]
        lines += [" | ".join("NULL" if v is None else str(v) for v in row) for row in shown]
        note = f"({self.n_rows} row{'s' if self.n_rows != 1 else ''}"
        if self.n_rows > len(shown):
            note += f", first {len(shown)} shown"
        if self.truncated:
            note += ", truncated by the row limit"
        lines.append(note + ")")
        return "\n".join(lines)


# -- static check ---------------------------------------------------------------------

#: Leading keywords of a query the tool will run.
_ALLOWED_FIRST = ("SELECT", "WITH")

#: Keywords that never belong in a read-only query. ``REPLACE`` is left out because
#: ``replace()`` is also a string function; ``INSERT OR REPLACE`` is caught by INSERT.
FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "ATTACH",
        "BEGIN",
        "COMMIT",
        "CREATE",
        "DELETE",
        "DETACH",
        "DROP",
        "INSERT",
        "PRAGMA",
        "REINDEX",
        "RELEASE",
        "ROLLBACK",
        "SAVEPOINT",
        "UPDATE",
        "UPSERT",
        "VACUUM",
    }
)

_LEXEME = re.compile(
    r"""
      (?P<line_comment>--[^\n]*)
    | (?P<block_comment>/\*.*?(?:\*/|\Z))
    | (?P<string>'(?:[^']|'')*'?)
    | (?P<quoted>"(?:[^"]|"")*"?|`[^`]*`?|\[[^\]]*\]?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<semicolon>;)
    | (?P<other>.)
    """,
    re.VERBOSE | re.DOTALL,
)


def _code_tokens(sql: str) -> list[str]:
    """Upper-cased keywords/identifiers and ``;`` outside comments, strings and quotes."""
    tokens = []
    for match in _LEXEME.finditer(sql):
        kind = match.lastgroup
        if kind == "word":
            tokens.append(match.group().upper())
        elif kind == "semicolon":
            tokens.append(";")
    return tokens


def check_select(sql: str, max_chars: int = SQLGuardrails.max_sql_chars) -> str:
    """Check that ``sql`` is a single read-only query and return it without a final ``;``.

    Args:
        sql: The query text.
        max_chars: Longest accepted text.

    Raises:
        UnsafeQueryError: with a message saying what to change.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeQueryError("the query is empty")
    if len(sql) > max_chars:
        raise UnsafeQueryError(f"the query is {len(sql)} characters; the limit is {max_chars}")
    tokens = _code_tokens(sql)
    while tokens and tokens[-1] == ";":
        tokens.pop()
    if ";" in tokens:
        raise UnsafeQueryError("only one statement per query is allowed")
    if not tokens or tokens[0] not in _ALLOWED_FIRST:
        first = tokens[0] if tokens else "nothing"
        raise UnsafeQueryError(f"queries must start with SELECT or WITH, not {first}")
    forbidden = sorted(FORBIDDEN_KEYWORDS.intersection(tokens))
    if forbidden:
        raise UnsafeQueryError(
            f"read-only tool: {', '.join(forbidden)} is not allowed; write a SELECT query"
        )
    return sql.strip().rstrip(";").rstrip()


# -- authorizer -----------------------------------------------------------------------

_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)
_FORBIDDEN_FUNCTIONS = frozenset({"load_extension"})


def _authorizer(
    action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None
) -> int:
    """SQLite authorizer: allow reads and harmless functions, deny everything else."""
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _FORBIDDEN_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


# -- the tool -------------------------------------------------------------------------


class ReadOnlySQLTool:
    """Run read-only SQL against a SQLite database, with guardrails.

    Args:
        database: Path to a database file, or a SQLite URI when ``uri=True`` (for
            example a shared-cache in-memory database from
            :class:`~expagent.warehouse.Warehouse`).
        uri: Treat ``database`` as a URI, used as given. A plain path is always opened
            with ``mode=ro``.
        guardrails: Row, time and length limits; defaults to :class:`SQLGuardrails`.

    Raises:
        QueryError: if a database file doesn't exist or can't be opened.
    """

    def __init__(
        self,
        database: str | Path,
        *,
        uri: bool = False,
        guardrails: SQLGuardrails | None = None,
    ) -> None:
        self.guardrails = guardrails if guardrails is not None else SQLGuardrails()
        if uri:
            target = str(database)
        else:
            path = Path(database).resolve()
            if not path.is_file():
                raise QueryError(f"database file not found: {path}")
            target = f"{path.as_uri()}?mode=ro"
        try:
            conn = sqlite3.connect(target, uri=True)
        except sqlite3.Error as exc:  # pragma: no cover - depends on the filesystem
            raise QueryError(f"could not open the database: {exc}") from exc
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        self._conn: sqlite3.Connection | None = conn

    def close(self) -> None:
        """Close the tool's connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ReadOnlySQLTool:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def run(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        max_rows: int | None = None,
    ) -> QueryResult:
        """Run one read-only query and return its rows.

        Args:
            sql: A single ``SELECT`` (or ``WITH ... SELECT``) statement.
            params: Values for ``?`` or ``:name`` placeholders. Use these for values
                instead of formatting them into the SQL.
            max_rows: Row limit for this query; at most the tool's ``max_rows``.

        Raises:
            UnsafeQueryError: if the SQL isn't a single read-only query, or SQLite's
                authorizer refuses an operation in it.
            QueryTimeoutError: if the query runs longer than ``timeout_s``.
            QueryError: for any other SQLite error (syntax, unknown column, ...).
        """
        if self._conn is None:
            raise QueryError("the SQL tool is closed")
        limit = self.guardrails.max_rows if max_rows is None else max_rows
        if not 1 <= limit <= self.guardrails.max_rows:
            raise ValueError(f"max_rows must be between 1 and {self.guardrails.max_rows}")
        query = check_select(sql, self.guardrails.max_sql_chars)

        conn = self._conn
        start = time.perf_counter()
        deadline = start + self.guardrails.timeout_s
        timed_out = False

        def progress() -> int:
            nonlocal timed_out
            if time.perf_counter() > deadline:
                timed_out = True
                return 1  # non-zero interrupts the query
            return 0

        conn.set_progress_handler(progress, self.guardrails.progress_interval)
        cursor = conn.cursor()
        try:
            cursor.execute(query, params if params is not None else ())
            fetched = cursor.fetchmany(limit + 1)
        except sqlite3.DatabaseError as exc:
            if timed_out:
                raise QueryTimeoutError(
                    f"the query ran longer than {self.guardrails.timeout_s:g}s and was "
                    "stopped; aggregate in SQL or filter to fewer rows"
                ) from exc
            if "not authorized" in str(exc) or "readonly" in str(exc).replace("-", ""):
                raise UnsafeQueryError(f"read-only tool: {exc}") from exc
            raise QueryError(str(exc)) from exc
        finally:
            conn.set_progress_handler(None, 0)
            cursor.close()
            # A SELECT never opens a write transaction, but make sure nothing lingers.
            if conn.in_transaction:  # pragma: no cover - defensive
                conn.rollback()

        columns = [d[0] for d in cursor.description] if cursor.description else []
        truncated = len(fetched) > limit
        return QueryResult(
            sql=query,
            columns=columns,
            rows=[list(r) for r in fetched[:limit]],
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - start) * 1_000,
        )

    def query_frame(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        """:meth:`run` and return a DataFrame; raises if the row limit cut the result.

        Use this when the caller needs every row (for example per-arm aggregates); an
        incomplete frame would silently bias any statistic computed from it.
        """
        result = self.run(sql, params, max_rows=max_rows)
        if result.truncated:
            raise QueryError(
                f"the result has more than {result.n_rows} rows; aggregate in SQL "
                "(GROUP BY) or raise the row limit"
            )
        return result.to_frame()


__all__ = [
    "FORBIDDEN_KEYWORDS",
    "QueryError",
    "QueryResult",
    "QueryTimeoutError",
    "ReadOnlySQLTool",
    "SQLGuardrails",
    "SQLToolError",
    "UnsafeQueryError",
    "check_select",
]
