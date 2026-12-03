"""Shared building blocks: p-values, intervals, input checks and the relative-lift delta method."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from expagent.stats.result import Alternative

ArrayLike = Sequence[float] | NDArray[np.floating] | NDArray[np.integer] | NDArray[np.bool_]


def check_alpha(alpha: float) -> None:
    """Raise unless ``0 < alpha < 1``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def as_sample(values: ArrayLike, name: str, min_size: int = 1) -> NDArray[np.float64]:
    """Convert to a 1-D float array, rejecting NaN/inf and samples that are too small.

    Missing values are rejected rather than silently dropped: which rows are missing is
    an analysis decision (e.g. fares only exist for completed rides), so the caller makes it.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size < min_size:
        raise ValueError(f"{name} needs at least {min_size} observations, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values; drop or impute them first")
    return arr


def _sf(x: float, df: float | None) -> float:
    """Survival function of the t distribution (or the standard normal if ``df`` is None)."""
    return float(stats.norm.sf(x) if df is None else stats.t.sf(x, df))


def _ppf(q: float, df: float | None) -> float:
    """Quantile function of the t distribution (or the standard normal if ``df`` is None)."""
    return float(stats.norm.ppf(q) if df is None else stats.t.ppf(q, df))


def p_value(statistic: float, alternative: Alternative, df: float | None = None) -> float:
    """p-value of a t or z statistic (``df=None`` means z) for the given alternative."""
    if alternative is Alternative.TWO_SIDED:
        p = 2.0 * _sf(abs(statistic), df)
    elif alternative is Alternative.GREATER:
        p = _sf(statistic, df)
    else:
        p = _sf(-statistic, df)  # cdf(x) = sf(-x) for symmetric distributions
    return min(1.0, max(0.0, p))


def interval(
    estimate: float,
    se: float,
    alpha: float,
    alternative: Alternative,
    df: float | None = None,
) -> tuple[float, float]:
    """Wald-type interval ``estimate ± q · se`` that matches the alternative.

    Two-sided intervals use the ``1 - alpha/2`` quantile; one-sided intervals use the
    ``1 - alpha`` quantile and are unbounded on the other side.
    """
    if alternative is Alternative.TWO_SIDED:
        q = _ppf(1.0 - alpha / 2.0, df)
        return (estimate - q * se, estimate + q * se)
    q = _ppf(1.0 - alpha, df)
    if alternative is Alternative.GREATER:
        return (estimate - q * se, math.inf)
    return (-math.inf, estimate + q * se)


def relative_lift_interval(
    control: float,
    treatment: float,
    se_control: float,
    se_treatment: float,
    alpha: float,
    alternative: Alternative,
) -> tuple[float, float, float] | None:
    """Relative lift ``treatment / control - 1`` with a log-scale delta-method interval.

    The interval is built for ``log(treatment / control)`` and mapped back. The arms are
    independent, so a first-order Taylor expansion gives

        Var(log t - log c) ≈ se_t² / t² + se_c² / c².

    Working on the log scale keeps the interval inside ``(-1, inf)`` and makes it
    asymmetric like the sampling distribution of a ratio. The linear version
    (``Var(t/c) ≈ se_t²/c² + t² se_c²/c⁴``) is noticeably too wide when the control rate
    is small. Quantiles are normal because the delta method is asymptotic.

    Returns ``(lift, lower, upper)``, or ``None`` unless both estimates are positive
    (the relative lift of a zero or negative baseline isn't meaningful).
    """
    if control <= 0.0 or treatment <= 0.0:
        return None
    log_ratio = math.log(treatment / control)
    se = math.hypot(se_treatment / treatment, se_control / control)  # hypot: no overflow
    lower, upper = interval(log_ratio, se, alpha, alternative)
    return (_expm1(log_ratio), _expm1(lower), _expm1(upper))


def _expm1(x: float) -> float:
    """``exp(x) - 1`` that returns ``inf`` instead of overflowing.

    A control mean barely above zero makes the log-scale standard error huge, and the
    upper end of the interval would otherwise overflow a float.
    """
    return math.inf if x > _MAX_LOG else math.expm1(x)


_MAX_LOG = math.log(sys.float_info.max)
