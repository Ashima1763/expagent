"""A/A simulation: does a test's false-positive rate match its nominal alpha?

In an A/A test both arms get the same experience, so every "significant" result is a
false positive and should happen with probability ``alpha``. Running many simulated A/A
tests is the standard way to validate an analysis pipeline before trusting it with real
decisions: a test that ignores clustering, peeks, or uses the wrong variance rejects far
more often than ``alpha``.

Two entry points:

* :func:`simulate_aa` runs any test on any data generator. You supply a function that
  takes a random generator and returns a :class:`~expagent.stats.TestResult` (or a
  p-value) for one A/A replicate.
* :func:`rerandomization_aa` is the common special case of re-splitting one fixed set
  of units (e.g. pre-period data from the warehouse) into two fake arms many times.

Both return an :class:`AASimulationResult` with the observed false-positive rate, an
exact (Clopper–Pearson) interval for it, an exact binomial test against ``alpha``, and a
Kolmogorov–Smirnov test of p-value uniformity. Under a correct test, p-values are
Uniform(0, 1) under the null hypothesis; the KS test checks the whole distribution, not
just the tail at ``alpha``. It is only informative for continuous test statistics:
discrete data with few units gives lumpy p-values that fail it without anything being
wrong.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from expagent.stats._inference import ArrayLike, as_sample, check_alpha
from expagent.stats.continuous import welch_ttest
from expagent.stats.ratio import delta_method_ratio_test
from expagent.stats.result import TestResult

#: One A/A replicate: draws data with the generator and returns a result or a p-value.
AATest = Callable[[np.random.Generator], TestResult | float]


class AASimulationResult(BaseModel):
    """Summary of many simulated A/A tests.

    Attributes:
        n_simulations: Number of A/A replicates.
        alpha: Nominal significance level; a replicate is a false positive if p < alpha.
        n_rejections: Number of false positives.
        false_positive_rate: ``n_rejections / n_simulations``.
        fpr_ci_lower: Lower end of the exact 95% interval for the false-positive rate.
        fpr_ci_upper: Upper end of that interval.
        binomial_p_value: Two-sided exact binomial test of ``n_rejections`` against
            ``Binomial(n_simulations, alpha)``.
        uniformity_p_value: Kolmogorov–Smirnov test of the p-values against Uniform(0, 1).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_simulations: int = Field(ge=1)
    alpha: float = Field(gt=0, lt=1)
    n_rejections: int = Field(ge=0)
    false_positive_rate: float = Field(ge=0, le=1)
    fpr_ci_lower: float = Field(ge=0, le=1)
    fpr_ci_upper: float = Field(ge=0, le=1)
    binomial_p_value: float = Field(ge=0, le=1)
    uniformity_p_value: float = Field(ge=0, le=1)

    def is_calibrated(self, significance: float = 0.01) -> bool:
        """Whether the false-positive rate is consistent with ``alpha``.

        ``True`` unless the binomial test rejects at ``significance``. With few
        simulations this has little power, so also look at the interval width.
        """
        return self.binomial_p_value >= significance

    def summary(self) -> str:
        """One-line, human-readable summary."""
        verdict = "calibrated" if self.is_calibrated() else "MISCALIBRATED"
        return (
            f"A/A: {self.n_rejections}/{self.n_simulations} false positives = "
            f"{self.false_positive_rate:.2%} (95% CI {self.fpr_ci_lower:.2%} to "
            f"{self.fpr_ci_upper:.2%}) vs alpha = {self.alpha:g}; binomial "
            f"p = {self.binomial_p_value:.3g}, uniformity p = {self.uniformity_p_value:.3g} "
            f"[{verdict}]"
        )


def summarise_p_values(p_values: ArrayLike, alpha: float = 0.05) -> AASimulationResult:
    """Summarise p-values from A/A replicates (e.g. computed elsewhere).

    Raises:
        ValueError: if there are no p-values or any is outside ``[0, 1]``.
    """
    check_alpha(alpha)
    p = as_sample(p_values, "p_values", min_size=1)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p-values must be in [0, 1]")
    n = p.size
    k = int(np.sum(p < alpha))
    binom = stats.binomtest(k, n, alpha)
    ci = binom.proportion_ci(confidence_level=0.95, method="exact")
    return AASimulationResult(
        n_simulations=n,
        alpha=alpha,
        n_rejections=k,
        false_positive_rate=k / n,
        fpr_ci_lower=float(ci.low),
        fpr_ci_upper=float(ci.high),
        binomial_p_value=float(min(1.0, binom.pvalue)),
        uniformity_p_value=float(stats.kstest(p, "uniform").pvalue),
    )


def simulate_aa(
    run_test: AATest,
    n_simulations: int = 1000,
    *,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> AASimulationResult:
    """Run ``run_test`` ``n_simulations`` times and summarise the false-positive rate.

    Args:
        run_test: One A/A replicate. It receives a :class:`numpy.random.Generator`
            (shared across replicates, so the whole run is reproducible from ``seed``)
            and returns a :class:`TestResult` or a p-value.
        n_simulations: Number of replicates.
        alpha: Level at which a replicate counts as a false positive (``p < alpha``).
        seed: Seed of the generator.
    """
    check_alpha(alpha)
    if int(n_simulations) != n_simulations or n_simulations < 1:
        raise ValueError(f"n_simulations must be a positive integer, got {n_simulations}")
    rng = np.random.default_rng(seed)
    p_values = np.empty(int(n_simulations))
    for i in range(int(n_simulations)):
        outcome = run_test(rng)
        p_values[i] = outcome.p_value if isinstance(outcome, TestResult) else float(outcome)
    return summarise_p_values(p_values, alpha)


def rerandomization_aa(
    values: ArrayLike,
    denominator: ArrayLike | None = None,
    *,
    n_simulations: int = 1000,
    treatment_share: float = 0.5,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> AASimulationResult:
    """A/A test by repeatedly re-splitting one fixed set of units into two fake arms.

    Each replicate shuffles the units and puts ``round(n · treatment_share)`` of them in
    a fake treatment arm. With one value per unit the replicate runs
    :func:`~expagent.stats.welch_ttest`; with a ``denominator`` it runs
    :func:`~expagent.stats.delta_method_ratio_test` on ``values / denominator``.

    Typical use: before a test, take a pre-period of unit-level totals from the
    warehouse and check that the planned analysis rejects about ``alpha`` of the time.

    Raises:
        ValueError: on NaN/inf, mismatched lengths, or a split leaving an arm with fewer
            than 2 units.
    """
    y = as_sample(values, "values", min_size=4)
    x = None if denominator is None else as_sample(denominator, "denominator", min_size=4)
    if x is not None and x.size != y.size:
        raise ValueError(f"values and denominator differ in length: {y.size} vs {x.size}")
    if not 0.0 < treatment_share < 1.0:
        raise ValueError(f"treatment_share must be in (0, 1), got {treatment_share}")
    n = y.size
    n_treat = round(n * treatment_share)
    if not 2 <= n_treat <= n - 2:
        raise ValueError(f"treatment_share {treatment_share} leaves an arm with < 2 units")

    def replicate(rng: np.random.Generator) -> TestResult:
        order = rng.permutation(n)
        t, c = order[:n_treat], order[n_treat:]
        if x is None:
            return welch_ttest(y[c], y[t], alpha=alpha)
        return delta_method_ratio_test(y[c], x[c], y[t], x[t], alpha=alpha)

    return simulate_aa(replicate, n_simulations, alpha=alpha, seed=seed)
