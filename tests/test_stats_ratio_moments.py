"""Tests for the delta-method ratio test from per-arm sufficient statistics.

The moments form is what a warehouse returns after a ``GROUP BY``; it must agree with the
test on raw per-unit totals up to floating-point rounding.
"""

import math

import numpy as np
import pytest

from expagent.stats import (
    TestKind,
    UnitMoments,
    delta_method_ratio_test,
    delta_method_ratio_test_from_moments,
    ratio_estimate,
    ratio_estimate_from_moments,
)


def clustered_arm(rng: np.random.Generator, n_units: int, scale: float = 1.0):
    sessions = rng.poisson(rng.gamma(0.7, 3.0 / 0.7, n_units)) + 1
    rates = np.clip(rng.beta(2.0, 4.0, n_units) * scale, 0.0, 1.0)
    return rng.binomial(sessions, rates).astype(float), sessions.astype(float)


class TestUnitMoments:
    def test_from_totals_hand_computed(self):
        m = UnitMoments.from_totals([1.0, 0.0, 3.0], [2.0, 1.0, 4.0])
        assert m.n_units == 3
        assert m.sum_numerator == 4.0
        assert m.sum_denominator == 7.0
        assert m.sum_numerator_sq == 10.0
        assert m.sum_denominator_sq == 21.0
        assert m.sum_cross == 14.0

    def test_from_totals_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="differ in length"):
            UnitMoments.from_totals([1.0, 2.0], [1.0])

    def test_from_totals_rejects_nan(self):
        with pytest.raises(ValueError):
            UnitMoments.from_totals([1.0, float("nan")], [1.0, 1.0])


class TestRatioEstimateFromMoments:
    def test_matches_raw_estimate(self):
        y, x = clustered_arm(np.random.default_rng(0), 5_000)
        raw = ratio_estimate(y, x)
        mom = ratio_estimate_from_moments(UnitMoments.from_totals(y, x))
        assert mom.n_units == raw.n_units
        assert mom.ratio == pytest.approx(raw.ratio, rel=1e-12)
        assert mom.standard_error == pytest.approx(raw.standard_error, rel=1e-9)

    def test_matches_raw_estimate_for_large_continuous_totals(self):
        """Fares in INR: sums of squares are ~1e10, so check cancellation stays harmless."""
        rng = np.random.default_rng(1)
        rides = rng.poisson(5.0, 20_000).astype(float)
        fares = rides * rng.lognormal(np.log(120.0), 0.45, rides.size)
        raw = ratio_estimate(fares, rides)
        mom = ratio_estimate_from_moments(UnitMoments.from_totals(fares, rides))
        assert mom.ratio == pytest.approx(raw.ratio, rel=1e-12)
        assert mom.standard_error == pytest.approx(raw.standard_error, rel=1e-8)

    def test_reduces_to_mean_with_unit_denominators(self):
        y = np.random.default_rng(2).normal(10.0, 3.0, 400)
        est = ratio_estimate_from_moments(UnitMoments.from_totals(y, np.ones_like(y)))
        assert est.ratio == pytest.approx(y.mean())
        assert est.standard_error == pytest.approx(y.std(ddof=1) / math.sqrt(y.size))

    def test_constant_ratio_has_zero_standard_error(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        est = ratio_estimate_from_moments(UnitMoments.from_totals(0.5 * x, x))
        assert est.ratio == pytest.approx(0.5)
        assert est.standard_error == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"n_units": 1}, "at least 2 units"),
            ({"sum_denominator": 0.0}, "sums to zero"),
            ({"sum_denominator": -1.0}, "non-negative"),
            ({"sum_numerator_sq": -1.0}, "non-negative"),
            ({"sum_cross": float("inf")}, "finite"),
            ({"sum_numerator": float("nan")}, "finite"),
        ],
    )
    def test_validation(self, overrides, match):
        base = UnitMoments.from_totals([1.0, 2.0, 3.0], [1.0, 1.0, 2.0])
        bad = UnitMoments(**{**base.__dict__, **overrides})
        with pytest.raises(ValueError, match=match):
            ratio_estimate_from_moments(bad)


class TestRatioTestFromMoments:
    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_matches_raw_test(self, alternative):
        rng = np.random.default_rng(3)
        yc, xc = clustered_arm(rng, 3_000)
        yt, xt = clustered_arm(rng, 3_100, scale=1.05)
        raw = delta_method_ratio_test(yc, xc, yt, xt, alternative=alternative, metric="m")
        mom = delta_method_ratio_test_from_moments(
            UnitMoments.from_totals(yc, xc),
            UnitMoments.from_totals(yt, xt),
            alternative=alternative,
            metric="m",
        )
        assert mom.test is TestKind.DELTA_METHOD_RATIO_Z
        assert (mom.n_control, mom.n_treatment) == (raw.n_control, raw.n_treatment)
        for field in ("absolute_effect", "standard_error", "statistic", "p_value"):
            assert getattr(mom, field) == pytest.approx(getattr(raw, field), rel=1e-9)
        assert mom.relative_lift == pytest.approx(raw.relative_lift, rel=1e-9)
        assert mom.ci_lower == pytest.approx(raw.ci_lower, rel=1e-9)
        assert mom.ci_upper == pytest.approx(raw.ci_upper, rel=1e-9)
        assert mom.metric == "m"

    def test_rejects_bad_alpha(self):
        m = UnitMoments.from_totals([1.0, 2.0, 3.0], [1.0, 1.0, 2.0])
        with pytest.raises(ValueError):
            delta_method_ratio_test_from_moments(m, m, alpha=1.5)

    def test_rejects_zero_variance_in_both_arms(self):
        m = UnitMoments.from_totals([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        with pytest.raises(ValueError, match="zero variance"):
            delta_method_ratio_test_from_moments(m, m)
