"""Group-sequential testing with Lan–DeMets alpha spending.

Looking at a fixed-horizon test every day and stopping the first time ``p < 0.05``
inflates the false-positive rate: with 5 equally spaced looks it is 14.2%, with 10 looks
19.3% (Armitage, McPherson and Rowe, 1969). A group-sequential design fixes this by
raising the bar at each look so that the probability of *ever* crossing it under the
null hypothesis is ``alpha``.

The bar comes from an **alpha-spending function** ``α(t)`` (Lan and DeMets, 1983): the
total type I error that may have been used up by information fraction ``t`` (the share
of the planned sample observed so far). At look ``k`` the boundary ``c_k`` is chosen so
that the probability of first crossing at that look is ``α(t_k) − α(t_{k−1})``. Two
spending functions are provided:

* **O'Brien–Fleming type**: ``α(t) = 2 − 2Φ(z_{1−α/2} / √t)``. It spends almost nothing
  early, so early looks only stop for overwhelming effects and the final boundary stays
  close to the fixed-horizon one (2.03 instead of 1.96 for 5 looks at alpha 0.05).
* **Pocock type**: ``α(t) = α · ln(1 + (e − 1) t)``. It spends roughly evenly, giving
  nearly flat boundaries: easier to stop early, at the cost of a larger final boundary.

Here ``α`` is a one-sided level. A two-sided design with total ``alpha`` spends
``alpha / 2`` on each side with symmetric boundaries, the usual convention (it is what
gsDesign, rpact and the published tables use), so its boundaries equal those of a
one-sided design at ``alpha / 2``.

Because boundaries depend only on the fractions observed so far, looks don't have to
happen at the planned times: rebuild the design with the observed fractions and the
earlier boundaries stay the same.

**Computation.** The z-statistics at looks ``1..K`` behave like ``Z_k = B(t_k) / √t_k``
for a Brownian motion ``B`` with drift ``θ`` (``θ = 0`` under the null), so
``Corr(Z_i, Z_j) = √(t_i / t_j)``. Crossing probabilities are computed by the recursive
numerical integration of Armitage, McPherson and Rowe (Jennison and Turnbull, 2000,
ch. 19): the density of ``B(t_k)`` on the continuation region is carried from look to look
on a Simpson grid much finer than the standard deviation of each increment. The
implementation reproduces Jennison and Turnbull's tables to three decimals; the tests
also check it against scipy's multivariate normal CDF and against simulation.

Scope: efficacy boundaries only (no futility stopping), symmetric for two-sided tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, stats

from expagent.stats._inference import check_alpha
from expagent.stats.result import Alternative, TestResult

#: Grid points per standard deviation of the smallest increment between looks.
_POINTS_PER_SD = 24
#: Largest grid step allowed, whatever the increments.
_MAX_STEP = 0.05
#: One-sided continuation regions are truncated this many SDs below the mean of B(t).
_TAIL_SDS = 9.0
#: Spending increments below this are treated as zero when solving for a boundary.
_NEGLIGIBLE = 1e-13
#: Largest z boundary the solver returns (an increment of ~1e-300 spends nothing anyway).
_MAX_BOUNDARY = 37.0


class SpendingFunction(StrEnum):
    """Lan–DeMets alpha-spending function families."""

    OBRIEN_FLEMING = "obrien_fleming"
    POCOCK = "pocock"


class SequentialStatus(StrEnum):
    """What a sequential analysis says to do."""

    REJECT = "reject_null"  # a boundary was crossed: stop, the effect is significant
    CONTINUE = "continue"  # no boundary crossed and looks remain: keep collecting data
    FAIL_TO_REJECT = "fail_to_reject"  # the final look was reached without crossing


def alpha_spent(
    information_fraction: float,
    alpha: float,
    spending: SpendingFunction = SpendingFunction.OBRIEN_FLEMING,
) -> float:
    """Cumulative one-sided type I error the spending function allows by a fraction.

    ``alpha_spent(1, alpha) == alpha`` for both families. A two-sided design with total
    ``alpha`` spends ``2 · alpha_spent(t, alpha / 2)`` in total by fraction ``t``.
    """
    check_alpha(alpha)
    t = float(information_fraction)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"information fraction must be in [0, 1], got {t}")
    if t == 0.0:
        return 0.0
    spending = SpendingFunction(spending)
    if spending is SpendingFunction.OBRIEN_FLEMING:
        spent = 2.0 * stats.norm.sf(stats.norm.isf(alpha / 2.0) / math.sqrt(t))
    else:
        spent = alpha * math.log1p((math.e - 1.0) * t)
    return float(min(alpha, spent))


# --------------------------------------------------------------------------------------
# Numerical engine: recursive integration of the Brownian-motion density
# --------------------------------------------------------------------------------------


def _simpson_grid(lo: float, hi: float, step: float) -> tuple[NDArray, NDArray]:
    """Nodes and composite Simpson weights on ``[lo, hi]`` with spacing at most ``step``."""
    n_intervals = max(2, 2 * math.ceil((hi - lo) / (2.0 * step)))
    x = np.linspace(lo, hi, n_intervals + 1)
    h = (hi - lo) / n_intervals
    w = np.full(n_intervals + 1, 2.0)
    w[1::2] = 4.0
    w[0] = w[-1] = 1.0
    return x, w * h / 3.0


class _Recursion:
    """Carries the sub-density of ``B(t_k)`` on the continuation region from look to look.

    ``x`` holds grid nodes and ``mass`` the density times the quadrature weight, so
    ``mass.sum()`` is the probability of not having stopped yet. Before the first look,
    ``B(0) = 0`` is a point mass, which the same update formulas handle exactly.
    """

    def __init__(self, fractions: Sequence[float], drift: float, two_sided: bool) -> None:
        self.fractions = tuple(float(t) for t in fractions)
        self.drift = float(drift)
        self.two_sided = two_sided
        increments = np.diff((0.0, *self.fractions))
        self.step = min(_MAX_STEP, float(np.sqrt(increments.min())) / _POINTS_PER_SD)
        self.x: NDArray = np.zeros(1)
        self.mass: NDArray = np.ones(1)
        self.look = 0  # number of looks already processed
        self.t_prev = 0.0

    def _increment(self) -> tuple[float, float, float]:
        t = self.fractions[self.look]
        delta = t - self.t_prev
        return t, self.drift * delta, math.sqrt(delta)

    def exit_probabilities(self, z_boundary: float) -> tuple[float, float]:
        """P(first crossing at the next look) above and below, for boundary ``z_boundary``."""
        t, mean, sd = self._increment()
        b = z_boundary * math.sqrt(t)
        upper = float(np.dot(self.mass, stats.norm.sf((b - self.x - mean) / sd)))
        lower = 0.0
        if self.two_sided:
            lower = float(np.dot(self.mass, stats.norm.cdf((-b - self.x - mean) / sd)))
        return upper, lower

    def advance(self, z_boundary: float) -> None:
        """Move to the next look, keeping only paths that did not cross ``z_boundary``."""
        t, mean, sd = self._increment()
        b = z_boundary * math.sqrt(t)
        if self.two_sided:
            lo = -b
        else:
            lo = min(self.drift * t, 0.0) - _TAIL_SDS * math.sqrt(t)
            lo = min(lo, b - self.step * 2)
        y, w = _simpson_grid(lo, b, self.step)
        kernel = stats.norm.pdf((y[:, None] - self.x[None, :] - mean) / sd) / sd
        self.x = y
        self.mass = w * (kernel @ self.mass)
        self.t_prev = t
        self.look += 1


def _check_fractions(information_fractions: Sequence[float]) -> tuple[float, ...]:
    fractions = tuple(float(t) for t in information_fractions)
    if not fractions:
        raise ValueError("at least one look is needed")
    if not all(math.isfinite(t) and 0.0 < t <= 1.0 for t in fractions):
        raise ValueError(f"information fractions must be in (0, 1], got {fractions}")
    if any(b <= a for a, b in zip(fractions, fractions[1:], strict=False)):
        raise ValueError(f"information fractions must be strictly increasing, got {fractions}")
    return fractions


def boundary_crossing_probabilities(
    z_boundaries: Sequence[float],
    information_fractions: Sequence[float],
    *,
    drift: float = 0.0,
    two_sided: bool = True,
) -> NDArray[np.float64]:
    """Probability of *first* crossing the boundary at each look.

    Args:
        z_boundaries: Boundary on the z scale at each look (positive). A two-sided test
            rejects when ``|Z_k| ≥ c_k``, a one-sided test when ``Z_k ≥ c_k``.
        information_fractions: Strictly increasing fractions in ``(0, 1]``.
        drift: ``θ`` in ``Z_k ~ N(θ √t_k, 1)``; 0 gives the type I error. For a fixed
            design with standardised effect ``d`` and ``n`` units per arm at ``t = 1``,
            ``θ = d · √(n / 2)``.
        two_sided: Whether paths crossing ``−c_k`` also count.

    Returns:
        An array with one probability per look; its sum is the overall crossing
        probability (the type I error when ``drift == 0``, the power otherwise).
    """
    fractions = _check_fractions(information_fractions)
    bounds = [float(c) for c in z_boundaries]
    if len(bounds) != len(fractions):
        raise ValueError("need one boundary per information fraction")
    if not all(math.isfinite(c) and c > 0 for c in bounds):
        raise ValueError(f"boundaries must be positive and finite, got {bounds}")
    rec = _Recursion(fractions, drift, two_sided)
    out = np.empty(len(bounds))
    for k, c in enumerate(bounds):
        upper, lower = rec.exit_probabilities(c)
        out[k] = upper + lower
        if k + 1 < len(bounds):
            rec.advance(c)
    return out


def _solve_boundaries(
    fractions: tuple[float, ...], targets: Sequence[float], two_sided: bool
) -> list[float]:
    """Boundaries whose first-crossing probabilities under H0 equal ``targets``."""
    rec = _Recursion(fractions, 0.0, two_sided)
    sides = 2.0 if two_sided else 1.0
    bounds: list[float] = []
    for k, target in enumerate(targets):
        if target < _NEGLIGIBLE:
            # Nothing to spend: the unconditional tail is an (immaterially) conservative
            # stand-in, and keeps the root finder away from probabilities near 0.
            c = float(stats.norm.isf(max(target, 1e-300) / sides))
        else:

            def excess(c: float, target: float = target) -> float:
                return sum(rec.exit_probabilities(c)) - target

            c = float(optimize.brentq(excess, 1e-6, _MAX_BOUNDARY, xtol=1e-10, rtol=1e-12))
        c = min(c, _MAX_BOUNDARY)
        bounds.append(c)
        if k + 1 < len(fractions):
            rec.advance(c)
    return bounds


# --------------------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------------------


class GroupSequentialDesign(BaseModel):
    """Efficacy boundaries for a group-sequential test.

    Attributes:
        alpha: Total type I error (two-sided for a two-sided design).
        alternative: The alternative hypothesis. One-sided designs reject in one direction
            only; ``LESS`` rejects when ``−Z_k ≥ c_k``.
        spending: The alpha-spending function family.
        information_fractions: Share of the planned sample at each look, increasing to at
            most 1. A design whose last fraction is below 1 covers only the looks so far.
        z_boundaries: Boundary ``c_k`` on the z scale at each look.
        cumulative_alpha: Total error the spending function allows by look ``k``
            (``2·α(t_k)`` at level ``alpha / 2`` for two-sided designs).
        nominal_alpha: The p-value threshold equivalent to ``c_k`` at each look
            (``2·Φ̄(c_k)`` two-sided, ``Φ̄(c_k)`` one-sided). Stop when ``p < nominal``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(gt=0, lt=1)
    alternative: Alternative = Alternative.TWO_SIDED
    spending: SpendingFunction = SpendingFunction.OBRIEN_FLEMING
    information_fractions: tuple[float, ...]
    z_boundaries: tuple[float, ...]
    cumulative_alpha: tuple[float, ...]
    nominal_alpha: tuple[float, ...]

    @model_validator(mode="after")
    def _check_lengths(self) -> GroupSequentialDesign:
        _check_fractions(self.information_fractions)
        k = len(self.information_fractions)
        others = (self.z_boundaries, self.cumulative_alpha, self.nominal_alpha)
        if any(len(v) != k for v in others):
            raise ValueError("every per-look field needs one value per information fraction")
        return self

    @property
    def n_looks(self) -> int:
        """Number of looks (interim analyses plus the final one)."""
        return len(self.information_fractions)

    @property
    def two_sided(self) -> bool:
        """Whether the design rejects in both directions."""
        return self.alternative is Alternative.TWO_SIDED

    @property
    def is_complete(self) -> bool:
        """Whether the last look is at the full planned sample (fraction 1)."""
        return math.isclose(self.information_fractions[-1], 1.0)

    def to_frame(self) -> pd.DataFrame:
        """One row per look: fraction, z boundary, nominal p threshold and alpha spent."""
        return pd.DataFrame(
            {
                "look": range(1, self.n_looks + 1),
                "information_fraction": self.information_fractions,
                "z_boundary": self.z_boundaries,
                "nominal_alpha": self.nominal_alpha,
                "cumulative_alpha": self.cumulative_alpha,
            }
        )

    def summary(self) -> str:
        """One-line summary of the boundaries."""
        bounds = ", ".join(f"{c:.3f}" for c in self.z_boundaries)
        return (
            f"{self.n_looks}-look {self.spending.value} design ({self.alternative.value}, "
            f"alpha = {self.alpha:g}): z boundaries [{bounds}], final nominal "
            f"p < {self.nominal_alpha[-1]:.4g}"
        )


def group_sequential_design(
    looks: int | Sequence[float],
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    spending: SpendingFunction | str = SpendingFunction.OBRIEN_FLEMING,
) -> GroupSequentialDesign:
    """Compute efficacy boundaries for a group-sequential test.

    Args:
        looks: Either the number of equally spaced looks, or the information fraction of
            each look (e.g. ``n_k / n_planned``), strictly increasing in ``(0, 1]``.
        alpha: Total type I error of the design.
        alternative: Two-sided (symmetric boundaries) or one-sided.
        spending: O'Brien–Fleming-type (default) or Pocock-type spending.

    Example:
        >>> design = group_sequential_design(5)
        >>> [round(c, 2) for c in design.z_boundaries]
        [4.88, 3.36, 2.68, 2.29, 2.03]
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    spending = SpendingFunction(spending)
    if isinstance(looks, int):
        if looks < 1:
            raise ValueError(f"need at least one look, got {looks}")
        fractions = tuple((k + 1) / looks for k in range(looks))
    else:
        fractions = _check_fractions(looks)
    two_sided = alternative is Alternative.TWO_SIDED

    # Two-sided designs spend alpha / 2 on each side (D-021).
    sides = 2.0 if two_sided else 1.0
    cumulative = [sides * alpha_spent(t, alpha / sides, spending) for t in fractions]
    targets = np.diff((0.0, *cumulative))
    bounds = _solve_boundaries(fractions, targets, two_sided)
    nominal = [min(1.0, sides * float(stats.norm.sf(c))) for c in bounds]
    return GroupSequentialDesign(
        alpha=alpha,
        alternative=alternative,
        spending=spending,
        information_fractions=fractions,
        z_boundaries=tuple(bounds),
        cumulative_alpha=tuple(cumulative),
        nominal_alpha=tuple(nominal),
    )


def sequential_power(design: GroupSequentialDesign, drift: float) -> float:
    """Probability that the design rejects, for drift ``θ`` in the alternative's direction.

    ``θ`` is the expected z-statistic at the full planned sample (``t = 1``), so a fixed
    design with the same final sample has power ``Φ(θ − z_{1−α/2})`` (two-sided, ignoring
    the far tail). For ``LESS`` designs pass ``θ > 0`` for an effect in the "less" direction.
    """
    probs = boundary_crossing_probabilities(
        design.z_boundaries,
        design.information_fractions,
        drift=drift,
        two_sided=design.two_sided,
    )
    return float(min(1.0, probs.sum()))


def inflation_factor(design: GroupSequentialDesign, power: float = 0.8) -> float:
    """How much larger the maximum sample must be than a fixed design with the same power.

    Plan the fixed-horizon sample size with the Day 5 calculators, multiply by this factor,
    and the sequential design reaches ``power`` at its last look. It is computed as
    ``(θ_seq / θ_fixed)²`` where each ``θ`` solves "power = target" for its design.

    Raises:
        ValueError: if ``design`` doesn't end at information fraction 1.
    """
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    if not design.is_complete:
        raise ValueError("the inflation factor needs a design whose last look is at t = 1")
    fixed = group_sequential_design(
        1, alpha=design.alpha, alternative=design.alternative, spending=design.spending
    )

    def drift_for(d: GroupSequentialDesign) -> float:
        return float(
            optimize.brentq(lambda th: sequential_power(d, th) - power, 0.0, 20.0, xtol=1e-10)
        )

    return (drift_for(design) / drift_for(fixed)) ** 2


# --------------------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------------------


def z_statistic(result: TestResult | float) -> float:
    """The z-scale statistic of a result, for comparison with z boundaries.

    z-tests are returned unchanged. A t statistic is mapped to the z value with the same
    tail probability, ``sign(t) · Φ̄⁻¹(T_df(|t|))``, which for large ``df`` is ``t`` itself.
    """
    if not isinstance(result, TestResult):
        z = float(result)
        if math.isnan(z):
            raise ValueError("statistic is NaN")
        return z
    if result.df is None:
        return result.statistic
    t = result.statistic
    tail = float(stats.t.sf(abs(t), result.df))
    return math.copysign(float(stats.norm.isf(tail)), t)


class SequentialLook(BaseModel):
    """One interim (or final) look of a sequential analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    look: int = Field(ge=1)
    information_fraction: float = Field(gt=0, le=1)
    z: float
    z_boundary: float = Field(gt=0)
    nominal_alpha: float = Field(ge=0, le=1)
    crossed: bool


class SequentialDecision(BaseModel):
    """Outcome of monitoring a test against a group-sequential design.

    Attributes:
        design: The design the looks were compared against.
        looks: Every look supplied, with whether it crossed its boundary.
        status: ``REJECT`` at the first crossing, ``FAIL_TO_REJECT`` if the final look of
            a complete design was reached without one, ``CONTINUE`` otherwise.
        stopped_at_look: The first look that crossed (1-based), or ``None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    design: GroupSequentialDesign
    looks: tuple[SequentialLook, ...]
    status: SequentialStatus
    stopped_at_look: int | None = None

    @property
    def reject(self) -> bool:
        """Whether the null hypothesis is rejected."""
        return self.status is SequentialStatus.REJECT

    def summary(self) -> str:
        """One-line summary of where the analysis stands."""
        index = -1 if self.stopped_at_look is None else self.stopped_at_look - 1
        last = self.looks[index]
        where = (
            f"look {last.look}/{self.design.n_looks} "
            f"(t = {last.information_fraction:.2f}): z = {last.z:+.3f} vs boundary "
            f"{last.z_boundary:.3f}"
        )
        if self.status is SequentialStatus.REJECT:
            return f"REJECT H0 at {where}"
        if self.status is SequentialStatus.CONTINUE:
            return f"CONTINUE after {where}"
        return f"FAIL TO REJECT H0 at the final {where}"


def sequential_test(
    statistics: Sequence[TestResult | float], design: GroupSequentialDesign
) -> SequentialDecision:
    """Compare the statistics observed so far with a design's boundaries.

    Args:
        statistics: One entry per look made so far, in order: a :class:`TestResult` on
            the cumulative data at that look, or a z statistic (positive when treatment is
            higher). t statistics are converted with :func:`z_statistic`.
        design: The design. If the looks didn't happen at its fractions, rebuild it with
            :func:`group_sequential_design` and the *observed* fractions first; boundaries
            at earlier looks don't change when later fractions do.

    Raises:
        ValueError: if there are no statistics or more than the design has looks.
    """
    if not statistics:
        raise ValueError("need at least one look")
    if len(statistics) > design.n_looks:
        raise ValueError(
            f"{len(statistics)} looks supplied but the design has {design.n_looks}"
        )
    looks: list[SequentialLook] = []
    for k, s in enumerate(statistics):
        z = z_statistic(s)
        c = design.z_boundaries[k]
        if design.alternative is Alternative.TWO_SIDED:
            crossed = abs(z) >= c
        elif design.alternative is Alternative.GREATER:
            crossed = z >= c
        else:
            crossed = -z >= c
        looks.append(
            SequentialLook(
                look=k + 1,
                information_fraction=design.information_fractions[k],
                z=z,
                z_boundary=c,
                nominal_alpha=design.nominal_alpha[k],
                crossed=crossed,
            )
        )
    first = next((lk.look for lk in looks if lk.crossed), None)
    if first is not None:
        status = SequentialStatus.REJECT
    elif len(looks) == design.n_looks and design.is_complete:
        status = SequentialStatus.FAIL_TO_REJECT
    else:
        status = SequentialStatus.CONTINUE
    return SequentialDecision(
        design=design, looks=tuple(looks), status=status, stopped_at_look=first
    )
