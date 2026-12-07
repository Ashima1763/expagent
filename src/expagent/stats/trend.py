"""Daily lifts and a test for a lift that changes over the experiment (novelty).

A novelty effect shows up as a relative lift that is large on the first days and
shrinks as users get used to the change. :func:`daily_lift` estimates the lift on one
day from each arm's per-unit sufficient statistics, on the log scale
(``log(t / c)``, whose delta-method variance is ``se_t² / t² + se_c² / c²``).
:func:`lift_trend` compares the first few days with the rest.

The daily estimates are correlated in one main way: the same units appear on many days,
so a chance imbalance between the arms shifts every day's lift by about the same amount.
A constant shift cancels in the early-minus-late contrast, so the test is robust to it.
The late-window interval on its own is not (it treats days as independent), so it is
somewhat too narrow and is reported as a description, not a test (D-029).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from expagent.stats.ratio import UnitMoments, ratio_estimate_from_moments

NOVELTY_ALPHA = 0.01
"""Default significance level for flagging a changing lift."""


class DailyLift(BaseModel):
    """The relative lift on one day of the experiment.

    Attributes:
        day: Day of the experiment (0 is the first day).
        n_control: Control units with sessions that day.
        n_treatment: Treatment units with sessions that day.
        control: Control ratio estimate that day.
        treatment: Treatment ratio estimate that day.
        log_ratio: ``log(treatment / control)``.
        se_log_ratio: Delta-method standard error of ``log_ratio``.
    """

    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=0)
    n_control: int = Field(ge=2)
    n_treatment: int = Field(ge=2)
    control: float = Field(gt=0)
    treatment: float = Field(gt=0)
    log_ratio: float
    se_log_ratio: float = Field(gt=0)

    @property
    def relative_lift(self) -> float:
        """``treatment / control - 1``."""
        return math.expm1(self.log_ratio)


def daily_lift(day: int, control: UnitMoments, treatment: UnitMoments) -> DailyLift:
    """The lift on one day from each arm's per-unit moments for that day.

    Raises:
        ValueError: if either arm's ratio is not positive (the log lift is undefined)
            or its standard error is zero.
    """
    c = ratio_estimate_from_moments(control)
    t = ratio_estimate_from_moments(treatment)
    if c.ratio <= 0 or t.ratio <= 0:
        raise ValueError(f"day {day}: the log lift needs positive ratios in both arms")
    se = math.sqrt((c.standard_error / c.ratio) ** 2 + (t.standard_error / t.ratio) ** 2)
    if se <= 0:
        raise ValueError(f"day {day}: the lift has zero variance")
    return DailyLift(
        day=day,
        n_control=c.n_units,
        n_treatment=t.n_units,
        control=c.ratio,
        treatment=t.ratio,
        log_ratio=math.log(t.ratio / c.ratio),
        se_log_ratio=se,
    )


class LiftTrend(BaseModel):
    """How the daily lift changes over the experiment.

    The test compares the lift in the first ``early_days`` days with the lift over the
    rest: novelty is front-loaded, so this contrast has more power against it than a
    straight-line slope, and like the slope it cancels a constant shift common to all
    days (D-029). The weighted slope is reported as a description.

    Attributes:
        days: The daily lifts, in day order.
        early_days: Number of days in the early window.
        early_lift: Precision-weighted relative lift over the early window.
        late_lift: The same over the remaining days.
        late_ci_lower: Lower end of a 95% interval for ``late_lift`` (days treated as
            independent, so somewhat too narrow; see the module docstring).
        late_ci_upper: Upper end of that interval.
        z: ``(early log lift - late log lift) / se``.
        p_value: Two-sided p-value for equal early and late lifts.
        alpha: Level at which :attr:`changing` is judged.
        slope: Weighted least-squares slope of the log lift per day (descriptive).
        slope_se: Standard error of the slope.
    """

    model_config = ConfigDict(frozen=True)

    days: tuple[DailyLift, ...]
    early_days: int = Field(ge=1)
    early_lift: float
    late_lift: float
    late_ci_lower: float
    late_ci_upper: float
    z: float
    p_value: float = Field(ge=0, le=1)
    alpha: float = Field(gt=0, lt=1)
    slope: float
    slope_se: float = Field(gt=0)

    @property
    def changing(self) -> bool:
        """Whether early and late lifts differ significantly at ``alpha``."""
        return self.p_value < self.alpha

    @property
    def fading(self) -> bool:
        """A significant move of the lift towards zero after the first days: novelty.

        True when the contrast is significant and the late log lift is smaller in the
        direction of the early lift (a positive effect shrinking, or a negative one
        recovering).
        """
        early, late = math.log1p(self.early_lift), math.log1p(self.late_lift)
        return self.changing and (early - late) * early > 0

    def summary(self) -> str:
        """One line for an agent's context or a memo."""
        if self.fading:
            verdict = "FADING LIFT"
        elif self.changing:
            verdict = "CHANGING LIFT"
        else:
            verdict = "No change in the daily lift"
        return (
            f"{verdict}: first {self.early_days} of {len(self.days)} days {self.early_lift:+.2%}"
            f" vs later days {self.late_lift:+.2%} (95% CI {self.late_ci_lower:+.2%} to "
            f"{self.late_ci_upper:+.2%}); z = {self.z:+.2f}, p = {self.p_value:.3g} "
            f"(alpha {self.alpha:g}); slope {self.slope:+.4f} log-points/day"
        )


def _weighted_mean(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    return float(np.sum(w * y) / np.sum(w)), float(1.0 / math.sqrt(np.sum(w)))


def lift_trend(
    days: Sequence[DailyLift], *, early_days: int = 3, alpha: float = NOVELTY_ALPHA
) -> LiftTrend:
    """Test whether the lift in the first ``early_days`` days differs from the rest.

    Each window's log lift is the precision-weighted mean of its daily log lifts
    (weights ``1 / se²``), and the test is a z-test of their difference. The slope is
    that of ``numpy.polyfit(day, log_ratio, 1, w=1/se, cov="unscaled")``.

    Raises:
        ValueError: with fewer than ``early_days + 2`` days, duplicate days, or
            ``alpha`` outside (0, 1).
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if early_days < 1:
        raise ValueError(f"early_days must be >= 1, got {early_days}")
    ordered = sorted(days, key=lambda d: d.day)
    if len(ordered) < early_days + 2:
        raise ValueError(
            f"need at least {early_days + 2} days to compare the first {early_days} with "
            f"the rest, got {len(ordered)}"
        )
    x = np.array([d.day for d in ordered], dtype=float)
    if len(set(x)) != len(x):
        raise ValueError("duplicate days")
    y = np.array([d.log_ratio for d in ordered])
    w = 1.0 / np.array([d.se_log_ratio for d in ordered]) ** 2

    early, early_se = _weighted_mean(y[:early_days], w[:early_days])
    late, late_se = _weighted_mean(y[early_days:], w[early_days:])
    z = (early - late) / math.hypot(early_se, late_se)

    x_bar = np.sum(w * x) / np.sum(w)
    sxx = float(np.sum(w * (x - x_bar) ** 2))
    q = float(stats.norm.isf(0.025))
    return LiftTrend(
        days=tuple(ordered),
        early_days=early_days,
        early_lift=math.expm1(early),
        late_lift=math.expm1(late),
        late_ci_lower=math.expm1(late - q * late_se),
        late_ci_upper=math.expm1(late + q * late_se),
        z=z,
        p_value=float(2 * stats.norm.sf(abs(z))),
        alpha=alpha,
        slope=float(np.sum(w * (x - x_bar) * y) / sxx),
        slope_se=1.0 / math.sqrt(sxx),
    )


def lift_trend_from_moments(
    daily: dict[int, dict[str, UnitMoments]],
    *,
    early_days: int = 3,
    alpha: float = NOVELTY_ALPHA,
) -> LiftTrend:
    """:func:`lift_trend` from ``{day: {"control": ..., "treatment": ...}}`` moments."""
    lifts = [daily_lift(d, arms["control"], arms["treatment"]) for d, arms in daily.items()]
    return lift_trend(lifts, early_days=early_days, alpha=alpha)


__all__ = [
    "NOVELTY_ALPHA",
    "DailyLift",
    "LiftTrend",
    "daily_lift",
    "lift_trend",
    "lift_trend_from_moments",
]
