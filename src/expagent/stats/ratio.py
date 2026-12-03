"""Ratio metrics with delta-method standard errors.

Many marketplace metrics are ratios of two sums over the *same* randomization unit:
completed rides per session, fare per completed ride, wait time per ride. When the test
is randomized by rider but the metric is per session, sessions from one rider are
correlated, so treating them as independent understates the variance and inflates
false positives. The fix is to work at the unit level: for each unit ``i`` take the
numerator total ``Y_i`` and denominator total ``X_i``, and estimate the ratio of means

    R = Ȳ / X̄

with the delta-method variance (first-order Taylor expansion around the means)

    Var(R) ≈ (s_Y² - 2 R s_XY + R² s_X²) / (n X̄²)

where ``s`` are the sample (co)variances across units (``ddof=1``). When every
``X_i = 1`` this reduces to the usual ``s_Y² / n`` for a mean.

Reference: Deng, Knoblich and Lu (2018), "Applying the Delta Method in Metric Analytics:
A Practical Guide with Novel Ideas", KDD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from expagent.stats._inference import (
    ArrayLike,
    as_sample,
    check_alpha,
    interval,
    p_value,
    relative_lift_interval,
)
from expagent.stats.result import Alternative, TestKind, TestResult


@dataclass(frozen=True)
class RatioEstimate:
    """A ratio of means over randomization units with its delta-method standard error.

    Attributes:
        ratio: ``sum(numerator) / sum(denominator)`` (equal to ``Ȳ / X̄``).
        standard_error: Delta-method standard error of ``ratio``.
        n_units: Number of randomization units.
    """

    ratio: float
    standard_error: float
    n_units: int

    @property
    def unit_standard_deviation(self) -> float:
        """Per-unit standard deviation of the linearised metric, ``se · sqrt(n)``.

        This is the ``sd`` to plug into :func:`~expagent.stats.power.sample_size_means`
        when planning a test on this ratio metric from pre-period data.
        """
        return self.standard_error * math.sqrt(self.n_units)


def ratio_estimate(numerator: ArrayLike, denominator: ArrayLike) -> RatioEstimate:
    """Ratio of means ``Ȳ / X̄`` over units, with its delta-method standard error.

    Args:
        numerator: Per-unit numerator totals ``Y_i`` (e.g. completed rides per rider).
        denominator: Per-unit denominator totals ``X_i`` (e.g. sessions per rider).
            Units with ``X_i = 0`` are allowed (they still count toward ``n``), but the
            mean denominator must be positive.

    Raises:
        ValueError: on mismatched lengths, NaN/inf, fewer than 2 units, negative
            denominators, or a zero mean denominator.
    """
    y = as_sample(numerator, "numerator", min_size=2)
    x = as_sample(denominator, "denominator", min_size=2)
    if y.size != x.size:
        raise ValueError(f"numerator and denominator differ in length: {y.size} vs {x.size}")
    if np.any(x < 0):
        raise ValueError("denominators must be non-negative")
    mean_x = float(np.mean(x))
    if mean_x == 0.0:
        raise ValueError("the denominator sums to zero; the ratio is undefined")

    n = y.size
    ratio = float(np.mean(y)) / mean_x
    cov = np.cov(y, x, ddof=1)
    var_y, cov_xy, var_x = float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])
    variance = (var_y - 2.0 * ratio * cov_xy + ratio**2 * var_x) / (n * mean_x**2)
    # The quadratic form equals Var(Y - R X) / (n X̄²) >= 0; clip rounding noise.
    return RatioEstimate(ratio=ratio, standard_error=math.sqrt(max(variance, 0.0)), n_units=n)


def delta_method_ratio_test(
    numerator_control: ArrayLike,
    denominator_control: ArrayLike,
    numerator_treatment: ArrayLike,
    denominator_treatment: ArrayLike,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
) -> TestResult:
    """z-test of the difference in a ratio metric between arms, using the delta method.

    Each arm's ratio and standard error come from :func:`ratio_estimate`; the arms are
    independent, so ``se(R_t - R_c) = sqrt(se_t² + se_c²)``. ``n_control`` and
    ``n_treatment`` in the result count randomization units, not denominator events.

    Raises:
        ValueError: see :func:`ratio_estimate`; also if both standard errors are 0.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    c = ratio_estimate(numerator_control, denominator_control)
    t = ratio_estimate(numerator_treatment, denominator_treatment)
    se = math.hypot(c.standard_error, t.standard_error)
    if se == 0.0:
        raise ValueError("both arms have zero variance; the test is undefined")

    diff = t.ratio - c.ratio
    statistic = diff / se
    lower, upper = interval(diff, se, alpha, alternative)
    relative = relative_lift_interval(
        c.ratio, t.ratio, c.standard_error, t.standard_error, alpha, alternative
    )
    return TestResult(
        test=TestKind.DELTA_METHOD_RATIO_Z,
        metric=metric,
        alternative=alternative,
        alpha=alpha,
        n_control=c.n_units,
        n_treatment=t.n_units,
        control_estimate=c.ratio,
        treatment_estimate=t.ratio,
        absolute_effect=diff,
        standard_error=se,
        statistic=statistic,
        df=None,
        p_value=p_value(statistic, alternative),
        ci_lower=lower,
        ci_upper=upper,
        relative_lift=None if relative is None else relative[0],
        relative_ci_lower=None if relative is None else relative[1],
        relative_ci_upper=None if relative is None else relative[2],
    )


def unit_totals(
    sessions: pd.DataFrame,
    numerator: str,
    denominator: str | None = None,
) -> pd.DataFrame:
    """Aggregate session rows to one row per randomization unit.

    Args:
        sessions: Session-level data with ``unit_id`` and ``variant`` columns, such as
            :attr:`expagent.simulator.SimulationResult.sessions`.
        numerator: Column summed into the numerator. NaNs count as 0, so ``"fare"``
            gives total fare over completed rides.
        denominator: Column summed into the denominator, or ``None`` to count sessions.

    Returns:
        A DataFrame with columns ``unit_id``, ``variant``, ``numerator`` and
        ``denominator``, sorted by ``unit_id``. Units with no sessions don't appear.

    Raises:
        ValueError: if a required column is missing or a unit appears in both arms.
    """
    needed = {"unit_id", "variant", numerator} | ({denominator} if denominator else set())
    missing = needed - set(sessions.columns)
    if missing:
        raise ValueError(f"sessions is missing column(s): {sorted(missing)}")
    if sessions.groupby("unit_id")["variant"].nunique().gt(1).any():
        raise ValueError("a unit appears in both arms; aggregate by the randomization unit")

    frame = pd.DataFrame(
        {
            "unit_id": sessions["unit_id"].to_numpy(),
            "variant": sessions["variant"].astype(str).to_numpy(),
            "numerator": sessions[numerator].astype("float64").fillna(0.0).to_numpy(),
            "denominator": (
                np.ones(len(sessions))
                if denominator is None
                else sessions[denominator].astype("float64").fillna(0.0).to_numpy()
            ),
        }
    )
    totals = frame.groupby(["unit_id", "variant"], sort=True, as_index=False)[
        ["numerator", "denominator"]
    ].sum()
    return totals.reset_index(drop=True)


def ratio_test_from_sessions(
    sessions: pd.DataFrame,
    numerator: str,
    denominator: str | None = None,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> TestResult:
    """Delta-method ratio test straight from session rows (see :func:`unit_totals`).

    Example: ``ratio_test_from_sessions(sessions, "ride_completed")`` tests completed
    rides per session, clustered by the randomization unit; and
    ``ratio_test_from_sessions(sessions, "fare", "ride_completed")`` tests mean fare per
    completed ride. The arm labels default to the simulator's ``Variant`` values.
    """
    totals = unit_totals(sessions, numerator, denominator)
    c = totals[totals["variant"] == control_label]
    t = totals[totals["variant"] == treatment_label]
    for label, rows in ((control_label, c), (treatment_label, t)):
        if rows.empty:
            raise ValueError(f"no units in the {label!r} arm")
    return delta_method_ratio_test(
        c["numerator"].to_numpy(),
        c["denominator"].to_numpy(),
        t["numerator"].to_numpy(),
        t["denominator"].to_numpy(),
        alpha=alpha,
        alternative=alternative,
        metric=metric if metric is not None else _default_label(numerator, denominator),
    )


def _default_label(numerator: str, denominator: str | None) -> str:
    return f"{numerator} per {denominator or 'session'}"
