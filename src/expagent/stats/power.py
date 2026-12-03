"""Power, sample size and minimum detectable effect (MDE) for two-arm tests.

The Planner uses these before a test starts ("how many riders do we need to detect a 2%
lift in completed rides?") and the Critic uses them afterwards ("was this null result
ever able to detect the effect we care about?").

Two metric families are covered, each matched to the test the toolkit actually runs:

* **Means** (:func:`power_means`, :func:`sample_size_means`, :func:`mde_means`). Power is
  exact for normal data with a common standard deviation: the t statistic follows a
  noncentral t distribution with ``n_c + n_t - 2`` degrees of freedom and noncentrality
  ``δ / (σ sqrt(1/n_c + 1/n_t))``. This is the textbook calculation behind Cohen's tables
  and G*Power. The toolkit's Welch test has practically the same power when the arms'
  variances are similar, which is the usual A/B situation.
* **Proportions** (:func:`power_proportions`, :func:`sample_size_proportions`,
  :func:`mde_proportions`). Normal approximation for the pooled two-proportion z-test,
  using the pooled variance under the null and the unpooled variance under the
  alternative (Fleiss, Levin and Paik, *Statistical Methods for Rates and Proportions*,
  ch. 4, without continuity correction). This matches
  :func:`~expagent.stats.proportions.two_proportion_ztest`.

Ratio metrics (completed rides per session, fare per ride) are planned as means of the
per-unit linearised metric: pass ``sd = ratio_estimate(y, x).unit_standard_deviation``,
computed on pre-period data, to the mean functions.

Sample sizes count **randomization units** (riders, drivers or city-days) per arm and are
the smallest integers that reach the target power. Allocation is given as the treatment
share of units; ``n_treatment = ceil(n_control * share / (1 - share))``.

Conventions: ``mde`` is always a positive magnitude. Under ``"less"`` it is a decrease;
under ``"greater"`` and ``"two-sided"`` it is an increase. For proportions the direction
matters because the variance depends on the rate, and an increase is the conservative
choice for baselines below 50%.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize, stats

from expagent.stats._inference import check_alpha
from expagent.stats.result import Alternative

_MAX_UNITS_PER_ARM = 10**12


class MetricType(StrEnum):
    """Which family of power calculation was used."""

    MEAN = "mean"
    PROPORTION = "proportion"


class PowerAnalysis(BaseModel):
    """Result of a sample-size or MDE calculation.

    Attributes:
        metric_type: Mean (t-test) or proportion (z-test) calculation.
        alternative: Alternative hypothesis of the planned test.
        alpha: Significance level of the planned test.
        target_power: The power that was asked for.
        achieved_power: Power at exactly ``n_control``/``n_treatment`` and
            ``absolute_mde``. At least ``target_power`` for a sample-size calculation
            (sizes are rounded up), equal to it for an MDE calculation.
        treatment_share: Share of units in treatment.
        n_control: Randomization units in control.
        n_treatment: Randomization units in treatment.
        absolute_mde: Detectable difference (treatment − control) as a positive magnitude.
        baseline: Control mean or rate, when known.
        relative_mde: ``absolute_mde / |baseline|``, when the baseline is known.
        standard_deviation: Per-unit standard deviation used (mean calculations only).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_type: MetricType
    alternative: Alternative
    alpha: float = Field(gt=0, lt=1)
    target_power: float = Field(gt=0, lt=1)
    achieved_power: float = Field(ge=0, le=1)
    treatment_share: float = Field(gt=0, lt=1)
    n_control: int = Field(ge=1)
    n_treatment: int = Field(ge=1)
    absolute_mde: float = Field(gt=0)
    baseline: float | None = None
    relative_mde: float | None = Field(default=None, gt=0)
    standard_deviation: float | None = Field(default=None, gt=0)

    @property
    def n_total(self) -> int:
        """Total randomization units across both arms."""
        return self.n_control + self.n_treatment

    def summary(self) -> str:
        """One-line, human-readable summary for logs and design specs."""
        effect = f"{self.absolute_mde:.4g} absolute"
        if self.relative_mde is not None:
            effect += f" ({self.relative_mde:.2%} relative)"
        return (
            f"{self.metric_type.value}: {self.n_control:,} control + {self.n_treatment:,} "
            f"treatment = {self.n_total:,} units to detect {effect} with "
            f"{self.achieved_power:.1%} power at alpha = {self.alpha:g} "
            f"({self.alternative.value})"
        )


# --- input checks ----------------------------------------------------------------------


def _check_power(power: float, alpha: float) -> None:
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    # With no effect a test rejects with probability alpha, so lower targets are trivial.
    if power <= alpha:
        raise ValueError(f"power ({power}) must exceed alpha ({alpha})")


def _check_share(share: float) -> None:
    if not 0.0 < share < 1.0:
        raise ValueError(f"treatment_share must be in (0, 1), got {share}")


def _check_sizes(n_control: int, n_treatment: int, minimum: int) -> None:
    for name, n in (("n_control", n_control), ("n_treatment", n_treatment)):
        if int(n) != n or n < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {n}")


def _check_sd(sd: float) -> None:
    if not (math.isfinite(sd) and sd > 0):
        raise ValueError(f"sd must be positive and finite, got {sd}")


def _resolve_mde(
    mde: float | None, relative_mde: float | None, baseline: float | None
) -> tuple[float, float | None]:
    """Return ``(absolute_mde, relative_mde)`` from exactly one of the two inputs."""
    if (mde is None) == (relative_mde is None):
        raise ValueError("give exactly one of mde (absolute) or relative_mde")
    if relative_mde is not None:
        if baseline is None or baseline == 0:
            raise ValueError("relative_mde needs a non-zero baseline")
        if not relative_mde > 0:
            raise ValueError(f"relative_mde must be positive, got {relative_mde}")
        return relative_mde * abs(baseline), relative_mde
    assert mde is not None  # narrowed by the first check
    if not (math.isfinite(mde) and mde > 0):
        raise ValueError(f"mde must be a positive magnitude, got {mde}")
    relative = None if baseline is None or baseline == 0 else mde / abs(baseline)
    return mde, relative


def _n_treatment(n_control: int, share: float) -> int:
    # Round before ceil so that e.g. share 0.5 doesn't give ceil(1.0000000000000002 * n).
    return max(1, math.ceil(round(n_control * share / (1.0 - share), 9)))


def _smallest_n(power_at: Callable[[int], float], target: float, minimum: int) -> int:
    """Smallest integer ``n >= minimum`` with ``power_at(n) >= target``.

    ``power_at`` must be non-decreasing in ``n``. Exponential search, then bisection.
    """
    if power_at(minimum) >= target:
        return minimum
    lo, hi = minimum, minimum * 2
    while power_at(hi) < target:
        lo, hi = hi, hi * 2
        if hi > _MAX_UNITS_PER_ARM:
            raise ValueError("the required sample size is unrealistically large (> 1e12)")
    while hi - lo > 1:  # invariant: power_at(lo) < target <= power_at(hi)
        mid = (lo + hi) // 2
        if power_at(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


# --- means -----------------------------------------------------------------------------


def power_means(
    effect: float,
    sd: float,
    n_control: int,
    n_treatment: int,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> float:
    """Power of a two-sample t-test to detect a true difference in means.

    Args:
        effect: True difference ``treatment − control`` (signed).
        sd: Per-unit standard deviation, assumed common to both arms.
        n_control: Units in control (at least 2).
        n_treatment: Units in treatment (at least 2).
        alpha: Significance level.
        alternative: Alternative hypothesis of the test.

    Returns:
        The probability of rejecting the null hypothesis. With ``effect = 0`` this is
        ``alpha`` (the false-positive rate).
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_sd(sd)
    _check_sizes(n_control, n_treatment, minimum=2)
    df = n_control + n_treatment - 2
    ncp = effect / (sd * math.sqrt(1.0 / n_control + 1.0 / n_treatment))
    if alternative is Alternative.TWO_SIDED:
        crit = stats.t.ppf(1.0 - alpha / 2.0, df)
        power = stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    elif alternative is Alternative.GREATER:
        power = stats.nct.sf(stats.t.ppf(1.0 - alpha, df), df, ncp)
    else:
        power = stats.nct.cdf(-stats.t.ppf(1.0 - alpha, df), df, ncp)
    return float(min(1.0, max(0.0, power)))


def sample_size_means(
    sd: float,
    mde: float | None = None,
    *,
    relative_mde: float | None = None,
    baseline_mean: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> PowerAnalysis:
    """Units per arm needed for a t-test to detect a difference in means.

    Give the effect either as an absolute ``mde`` or as ``relative_mde`` with
    ``baseline_mean`` (e.g. ``relative_mde=0.02, baseline_mean=180.0`` for a 2% lift on
    a ₹180 average fare).

    Example (Cohen's d = 0.5, two-sided, alpha 0.05, power 0.8): 64 per arm.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_power(power, alpha)
    _check_share(treatment_share)
    _check_sd(sd)
    absolute, relative = _resolve_mde(mde, relative_mde, baseline_mean)
    effect = -absolute if alternative is Alternative.LESS else absolute

    def power_at(n_control: int) -> float:
        n_t = max(2, _n_treatment(n_control, treatment_share))
        return power_means(effect, sd, n_control, n_t, alpha=alpha, alternative=alternative)

    n_c = _smallest_n(power_at, power, minimum=2)
    n_t = max(2, _n_treatment(n_c, treatment_share))
    return PowerAnalysis(
        metric_type=MetricType.MEAN,
        alternative=alternative,
        alpha=alpha,
        target_power=power,
        achieved_power=power_at(n_c),
        treatment_share=treatment_share,
        n_control=n_c,
        n_treatment=n_t,
        absolute_mde=absolute,
        baseline=baseline_mean,
        relative_mde=relative,
        standard_deviation=sd,
    )


def mde_means(
    sd: float,
    n_control: int,
    n_treatment: int,
    *,
    baseline_mean: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> PowerAnalysis:
    """Smallest difference in means a t-test with these sizes detects with ``power``.

    Useful after the fact: if a test came back flat, the MDE says which effects it could
    have ruled out. The result's ``relative_mde`` is filled in when ``baseline_mean`` is.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_power(power, alpha)
    _check_sd(sd)
    _check_sizes(n_control, n_treatment, minimum=2)
    sign = -1.0 if alternative is Alternative.LESS else 1.0

    def gap(delta: float) -> float:
        return (
            power_means(
                sign * delta, sd, n_control, n_treatment, alpha=alpha, alternative=alternative
            )
            - power
        )

    absolute = _solve_increasing(gap, upper=sd * math.sqrt(1.0 / n_control + 1.0 / n_treatment))
    relative = None if not baseline_mean else absolute / abs(baseline_mean)
    return PowerAnalysis(
        metric_type=MetricType.MEAN,
        alternative=alternative,
        alpha=alpha,
        target_power=power,
        achieved_power=power,
        treatment_share=n_treatment / (n_control + n_treatment),
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        absolute_mde=absolute,
        baseline=baseline_mean,
        relative_mde=relative,
        standard_deviation=sd,
    )


def _solve_increasing(gap: Callable[[float], float], upper: float) -> float:
    """Root of an increasing function on ``(0, inf)`` that is negative at 0."""
    while gap(upper) < 0:
        upper *= 2.0
    return float(optimize.brentq(gap, 0.0, upper, xtol=1e-12 * upper, rtol=1e-12))


# --- proportions -----------------------------------------------------------------------


def _check_rate(p: float, name: str) -> None:
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {p}")


def power_proportions(
    p_control: float,
    p_treatment: float,
    n_control: int,
    n_treatment: int,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> float:
    """Power of the pooled two-proportion z-test (normal approximation).

    With ``δ = p_t − p_c``, the null standard error ``σ₀`` uses the pooled rate
    ``p̄ = (n_c p_c + n_t p_t) / (n_c + n_t)`` and the alternative standard error ``σ₁``
    uses each arm's own rate. For ``"greater"``:

        power = Φ((δ − z_{1−α} σ₀) / σ₁)

    ``"less"`` mirrors it, and ``"two-sided"`` adds both tails with ``z_{1−α/2}``.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_rate(p_control, "p_control")
    _check_rate(p_treatment, "p_treatment")
    _check_sizes(n_control, n_treatment, minimum=1)
    pooled = (n_control * p_control + n_treatment * p_treatment) / (n_control + n_treatment)
    se0 = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_control + 1.0 / n_treatment))
    se1 = math.sqrt(
        p_control * (1.0 - p_control) / n_control
        + p_treatment * (1.0 - p_treatment) / n_treatment
    )
    delta = p_treatment - p_control
    if alternative is Alternative.TWO_SIDED:
        z = stats.norm.ppf(1.0 - alpha / 2.0)
        power = stats.norm.cdf((delta - z * se0) / se1) + stats.norm.cdf((-delta - z * se0) / se1)
    else:
        z = stats.norm.ppf(1.0 - alpha)
        signed = delta if alternative is Alternative.GREATER else -delta
        power = stats.norm.cdf((signed - z * se0) / se1)
    return float(min(1.0, max(0.0, power)))


def sample_size_proportions(
    baseline_rate: float,
    mde: float | None = None,
    *,
    relative_mde: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> PowerAnalysis:
    """Units per arm needed for a two-proportion z-test to detect a change in a rate.

    Give the effect either as an absolute ``mde`` in rate points (``0.01`` = one
    percentage point) or as ``relative_mde`` (``0.05`` = a 5% relative lift).

    Example: baseline 20%, MDE 5 points, two-sided, alpha 0.05, power 0.8 gives 1,094
    per arm (Fleiss' formula without continuity correction).

    Raises:
        ValueError: if the treated rate ``baseline ± mde`` falls outside ``(0, 1)``.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_power(power, alpha)
    _check_share(treatment_share)
    _check_rate(baseline_rate, "baseline_rate")
    absolute, relative = _resolve_mde(mde, relative_mde, baseline_rate)
    p_t = baseline_rate - absolute if alternative is Alternative.LESS else baseline_rate + absolute
    _check_rate(p_t, "the treated rate (baseline ± mde)")

    def power_at(n_control: int) -> float:
        n_t = _n_treatment(n_control, treatment_share)
        return power_proportions(
            baseline_rate, p_t, n_control, n_t, alpha=alpha, alternative=alternative
        )

    n_c = _smallest_n(power_at, power, minimum=1)
    return PowerAnalysis(
        metric_type=MetricType.PROPORTION,
        alternative=alternative,
        alpha=alpha,
        target_power=power,
        achieved_power=power_at(n_c),
        treatment_share=treatment_share,
        n_control=n_c,
        n_treatment=_n_treatment(n_c, treatment_share),
        absolute_mde=absolute,
        baseline=baseline_rate,
        relative_mde=relative,
    )


def mde_proportions(
    baseline_rate: float,
    n_control: int,
    n_treatment: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> PowerAnalysis:
    """Smallest change in a rate a two-proportion z-test with these sizes detects.

    Searches increases (decreases under ``"less"``) from ``baseline_rate``.

    Raises:
        ValueError: if even the largest possible change (to a rate of 0 or 1) doesn't
            reach the target power.
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    _check_power(power, alpha)
    _check_rate(baseline_rate, "baseline_rate")
    _check_sizes(n_control, n_treatment, minimum=1)
    decrease = alternative is Alternative.LESS
    room = baseline_rate if decrease else 1.0 - baseline_rate

    def gap(delta: float) -> float:
        p_t = baseline_rate - delta if decrease else baseline_rate + delta
        return (
            power_proportions(
                baseline_rate, p_t, n_control, n_treatment, alpha=alpha, alternative=alternative
            )
            - power
        )

    upper = room * (1.0 - 1e-9)
    if gap(upper) < 0:
        raise ValueError(
            f"no change in the rate reaches {power:.0%} power with "
            f"{n_control} + {n_treatment} units"
        )
    absolute = float(optimize.brentq(gap, 0.0, upper, xtol=1e-14, rtol=1e-12))
    return PowerAnalysis(
        metric_type=MetricType.PROPORTION,
        alternative=alternative,
        alpha=alpha,
        target_power=power,
        achieved_power=power,
        treatment_share=n_treatment / (n_control + n_treatment),
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        absolute_mde=absolute,
        baseline=baseline_rate,
        relative_mde=absolute / baseline_rate,
    )
