"""Tests for power, sample size and MDE calculators.

Checked three ways: against textbook tables (Cohen 1988 for t-tests, the Fleiss formula
for proportions), against closed-form normal approximations, and by simulation, running
the toolkit's own tests at the planned sample size and counting rejections.
"""

import math

import numpy as np
import pytest
from scipy import stats

from expagent.stats import (
    Alternative,
    MetricType,
    PowerAnalysis,
    delta_method_ratio_test,
    mde_means,
    mde_proportions,
    power_means,
    power_proportions,
    ratio_estimate,
    sample_size_means,
    sample_size_proportions,
    simulate_aa,
    two_proportion_ztest,
    welch_ttest,
)

Z_975 = stats.norm.ppf(0.975)
Z_80 = stats.norm.ppf(0.80)


def mc_tolerance(p: float, n_sims: int, k: float = 3.5) -> float:
    """``k`` binomial standard errors of an estimated rejection rate."""
    return k * math.sqrt(p * (1 - p) / n_sims)


# --- means: textbook values --------------------------------------------------------------


class TestMeansTextbook:
    @pytest.mark.parametrize(("d", "n"), [(0.2, 394), (0.5, 64), (0.8, 26)])
    def test_cohen_table(self, d, n):
        """Cohen (1988), Table 2.4.1: n per group for two-sided alpha 0.05, power 0.80."""
        r = sample_size_means(1.0, d)
        assert (r.n_control, r.n_treatment) == (n, n)
        assert r.achieved_power >= 0.8
        # n is the *smallest* size that reaches the target.
        assert power_means(d, 1.0, n - 1, n - 1) < 0.8

    def test_one_sided(self):
        """One-sided alpha 0.05, d = 0.5, power 0.80: 51 per group (G*Power)."""
        r = sample_size_means(1.0, 0.5, alternative="greater")
        assert r.n_control == 51
        assert r.alternative is Alternative.GREATER

    def test_scale_invariance(self):
        """Only the standardized effect d = mde / sd matters."""
        a = sample_size_means(1.0, 0.3)
        b = sample_size_means(40.0, 12.0)
        assert (a.n_control, a.n_treatment) == (b.n_control, b.n_treatment)

    def test_large_n_matches_normal_formula(self):
        """n = 2 (z_{1-α/2} + z_{1-β})² σ² / δ² when n is large enough for t ≈ z."""
        sd, mde = 1.0, 0.02
        normal = 2 * (Z_975 + Z_80) ** 2 * sd**2 / mde**2
        r = sample_size_means(sd, mde)
        assert r.n_control == pytest.approx(math.ceil(normal), abs=1)

    def test_unequal_allocation_matches_normal_formula(self):
        """With a treatment share s, N = (z + z)² σ² / (δ² s (1 - s))."""
        sd, mde, share = 1.0, 0.03, 0.2
        normal_total = (Z_975 + Z_80) ** 2 * sd**2 / (mde**2 * share * (1 - share))
        r = sample_size_means(sd, mde, treatment_share=share)
        assert r.n_treatment == math.ceil(r.n_control * share / (1 - share))
        assert r.n_total == pytest.approx(normal_total, rel=0.002)
        assert r.n_total > sample_size_means(sd, mde).n_total  # balanced is most efficient


# --- means: power function ---------------------------------------------------------------


class TestPowerMeans:
    @pytest.mark.parametrize("alternative", list(Alternative))
    def test_power_at_zero_effect_is_alpha(self, alternative):
        assert power_means(0.0, 1.0, 50, 70, alpha=0.05, alternative=alternative) == (
            pytest.approx(0.05, abs=1e-12)
        )

    def test_wrong_direction_has_less_than_alpha(self):
        assert power_means(-0.5, 1.0, 64, 64, alternative="greater") < 0.05
        assert power_means(0.5, 1.0, 64, 64, alternative="less") < 0.05
        assert power_means(-0.5, 1.0, 64, 64, alternative="less") == pytest.approx(
            power_means(0.5, 1.0, 64, 64, alternative="greater")
        )

    def test_two_sided_is_symmetric(self):
        assert power_means(0.3, 1.0, 40, 60) == pytest.approx(power_means(-0.3, 1.0, 40, 60))

    @pytest.mark.parametrize(
        ("effect", "n_c", "n_t", "alternative"),
        [(0.5, 64, 64, "two-sided"), (0.4, 40, 90, "two-sided"), (0.3, 80, 80, "greater")],
    )
    def test_matches_simulated_t_tests(self, effect, n_c, n_t, alternative):
        """Exact noncentral-t power vs the rejection rate of 20,000 simulated t-tests."""
        n_sims = 20_000
        rng = np.random.default_rng(5)
        c = rng.normal(0.0, 1.0, (n_sims, n_c))
        t = rng.normal(effect, 1.0, (n_sims, n_t))
        p = stats.ttest_ind(t, c, axis=1, alternative=alternative).pvalue
        expected = power_means(effect, 1.0, n_c, n_t, alternative=alternative)
        assert np.mean(p < 0.05) == pytest.approx(expected, abs=mc_tolerance(expected, n_sims))

    def test_planned_size_gives_target_power_with_welch(self):
        """End to end: plan with sample_size_means, test with the toolkit's Welch test."""
        plan = sample_size_means(15.0, 6.0)  # d = 0.4

        def replicate(rng):
            c = rng.normal(100.0, 15.0, plan.n_control)
            t = rng.normal(106.0, 15.0, plan.n_treatment)
            return welch_ttest(c, t)

        sim = simulate_aa(replicate, 2_000, seed=1)  # with an effect, the "FPR" is power
        assert sim.false_positive_rate == pytest.approx(0.8, abs=mc_tolerance(0.8, 2_000))


# --- means: MDE --------------------------------------------------------------------------


class TestMdeMeans:
    def test_inverts_power(self):
        r = mde_means(2.0, 300, 500)
        assert power_means(r.absolute_mde, 2.0, 300, 500) == pytest.approx(0.8, abs=1e-9)
        assert r.achieved_power == 0.8
        assert r.treatment_share == pytest.approx(500 / 800)

    def test_close_to_normal_formula(self):
        normal = (Z_975 + Z_80) * math.sqrt(2 / 64)
        r = mde_means(1.0, 64, 64)
        assert normal < r.absolute_mde < 1.01 * normal  # t quantiles are a little wider

    def test_round_trip_with_sample_size(self):
        plan = sample_size_means(3.0, 0.25)
        back = mde_means(3.0, plan.n_control, plan.n_treatment)
        assert back.absolute_mde <= 0.25
        assert back.absolute_mde == pytest.approx(0.25, rel=0.01)

    def test_relative_mde_from_baseline(self):
        r = mde_means(40.0, 5_000, 5_000, baseline_mean=180.0)
        assert r.relative_mde == pytest.approx(r.absolute_mde / 180.0)
        assert mde_means(40.0, 5_000, 5_000).relative_mde is None

    def test_one_sided_is_smaller_and_direction_free(self):
        two = mde_means(1.0, 200, 200).absolute_mde
        greater = mde_means(1.0, 200, 200, alternative="greater").absolute_mde
        less = mde_means(1.0, 200, 200, alternative="less").absolute_mde
        assert greater < two
        assert greater == pytest.approx(less)
        assert power_means(-less, 1.0, 200, 200, alternative="less") == pytest.approx(0.8)

    def test_more_units_detect_smaller_effects(self):
        mdes = [mde_means(1.0, n, n).absolute_mde for n in (100, 400, 1_600)]
        assert mdes[0] > mdes[1] > mdes[2]
        assert mdes[1] / mdes[2] == pytest.approx(2.0, rel=0.01)  # MDE ∝ 1/sqrt(n)


class TestSampleSizeMeansOptions:
    def test_relative_mde(self):
        r = sample_size_means(60.0, relative_mde=0.02, baseline_mean=180.0)
        assert r.absolute_mde == pytest.approx(3.6)
        assert r.relative_mde == pytest.approx(0.02)
        assert r.baseline == 180.0
        assert r.n_control == sample_size_means(60.0, 3.6).n_control

    def test_monotone_in_power_and_alpha(self):
        base = sample_size_means(1.0, 0.1).n_control
        assert sample_size_means(1.0, 0.1, power=0.9).n_control > base
        assert sample_size_means(1.0, 0.1, alpha=0.01).n_control > base
        assert sample_size_means(1.0, 0.1, alternative="greater").n_control < base
        assert sample_size_means(1.0, 0.1, alternative="less").n_control == (
            sample_size_means(1.0, 0.1, alternative="greater").n_control
        )

    def test_result_fields_and_summary(self):
        r = sample_size_means(60.0, relative_mde=0.02, baseline_mean=180.0)
        assert isinstance(r, PowerAnalysis)
        assert r.metric_type is MetricType.MEAN
        assert r.standard_deviation == 60.0
        assert r.n_total == r.n_control + r.n_treatment
        text = r.summary()
        assert f"{r.n_total:,} units" in text and "2.00% relative" in text
        assert PowerAnalysis.model_validate_json(r.model_dump_json()) == r

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (dict(sd=1.0), "exactly one"),
            (dict(sd=1.0, mde=0.1, relative_mde=0.1, baseline_mean=1.0), "exactly one"),
            (dict(sd=1.0, relative_mde=0.1), "baseline"),
            (dict(sd=1.0, relative_mde=0.1, baseline_mean=0.0), "baseline"),
            (dict(sd=1.0, relative_mde=-0.1, baseline_mean=2.0), "positive"),
            (dict(sd=1.0, mde=-0.1), "positive"),
            (dict(sd=0.0, mde=0.1), "sd"),
            (dict(sd=1.0, mde=0.1, power=1.0), "power"),
            (dict(sd=1.0, mde=0.1, power=0.04), "exceed alpha"),
            (dict(sd=1.0, mde=0.1, alpha=0.0), "alpha"),
            (dict(sd=1.0, mde=0.1, treatment_share=1.0), "treatment_share"),
        ],
    )
    def test_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            sample_size_means(**kwargs)

    def test_power_means_validation(self):
        with pytest.raises(ValueError, match="n_control"):
            power_means(0.1, 1.0, 1, 10)
        with pytest.raises(ValueError, match="sd"):
            power_means(0.1, float("nan"), 10, 10)
        with pytest.raises(ValueError):
            power_means(0.1, 1.0, 10, 10, alternative="bigger")


# --- proportions -------------------------------------------------------------------------


class TestProportionsTextbook:
    def test_fleiss_hand_worked(self):
        """Baseline 20% → 25%, two-sided alpha 0.05, power 0.80.

        Fleiss without continuity correction:
            n = [z_{α/2} sqrt(2 p̄ q̄) + z_β sqrt(p₁q₁ + p₂q₂)]² / δ²
              = [1.95996 · sqrt(2 · 0.225 · 0.775) + 0.84162 · sqrt(0.16 + 0.1875)]² / 0.05²
              = 1093.74 → 1,094 per arm
        """
        closed_form = (
            Z_975 * math.sqrt(2 * 0.225 * 0.775) + Z_80 * math.sqrt(0.16 + 0.1875)
        ) ** 2 / 0.05**2
        assert closed_form == pytest.approx(1093.74, abs=0.01)
        r = sample_size_proportions(0.20, 0.05)
        assert (r.n_control, r.n_treatment) == (1_094, 1_094)
        assert r.metric_type is MetricType.PROPORTION
        assert r.relative_mde == pytest.approx(0.25)
        assert power_proportions(0.20, 0.25, 1_093, 1_093) < 0.8 <= r.achieved_power

    def test_relative_mde(self):
        r = sample_size_proportions(0.20, relative_mde=0.10)
        assert r.absolute_mde == pytest.approx(0.02)
        assert r.n_control == sample_size_proportions(0.20, 0.02).n_control

    def test_small_baselines_need_more_units_for_the_same_relative_lift(self):
        sizes = [sample_size_proportions(p, relative_mde=0.05).n_control for p in (0.5, 0.2, 0.05)]
        assert sizes[0] < sizes[1] < sizes[2]

    def test_unequal_allocation(self):
        r = sample_size_proportions(0.20, 0.05, treatment_share=0.25)
        assert r.n_treatment == math.ceil(r.n_control / 3)
        assert r.achieved_power >= 0.8
        assert r.n_total > sample_size_proportions(0.20, 0.05).n_total

    def test_decrease_under_less(self):
        r = sample_size_proportions(0.20, 0.05, alternative="less")
        expected = power_proportions(0.20, 0.15, r.n_control, r.n_treatment, alternative="less")
        assert r.achieved_power == pytest.approx(expected)
        # A decrease from 20% has lower variance than an increase, so needs fewer units.
        assert r.n_control < sample_size_proportions(0.20, 0.05, alternative="greater").n_control

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (dict(baseline_rate=0.98, mde=0.05), "treated rate"),
            (dict(baseline_rate=0.03, mde=0.05, alternative="less"), "treated rate"),
            (dict(baseline_rate=1.0, mde=0.01), "baseline_rate"),
            (dict(baseline_rate=0.2), "exactly one"),
        ],
    )
    def test_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            sample_size_proportions(**kwargs)


class TestPowerProportions:
    @pytest.mark.parametrize("alternative", list(Alternative))
    def test_power_at_zero_effect_is_alpha(self, alternative):
        power = power_proportions(0.3, 0.3, 500, 800, alternative=alternative)
        assert power == pytest.approx(0.05, abs=1e-12)

    @pytest.mark.parametrize(
        ("p_c", "p_t", "n_c", "n_t", "alternative"),
        [
            (0.20, 0.25, 1_094, 1_094, "two-sided"),
            (0.10, 0.13, 800, 1_600, "two-sided"),
            (0.30, 0.27, 1_500, 1_500, "less"),
        ],
    )
    def test_matches_simulated_z_tests(self, p_c, p_t, n_c, n_t, alternative):
        """Rejection rate of the toolkit's own z-test on 3,000 simulated experiments."""
        expected = power_proportions(p_c, p_t, n_c, n_t, alternative=alternative)

        def replicate(rng):
            x_c, x_t = rng.binomial(n_c, p_c), rng.binomial(n_t, p_t)
            return two_proportion_ztest(x_c, n_c, x_t, n_t, alternative=alternative)

        sim = simulate_aa(replicate, 3_000, seed=2)
        assert sim.false_positive_rate == pytest.approx(
            expected, abs=mc_tolerance(expected, 3_000)
        )


class TestMdeProportions:
    def test_round_trip(self):
        r = mde_proportions(0.20, 1_094, 1_094)
        assert r.absolute_mde == pytest.approx(0.05, abs=2e-4)
        assert r.absolute_mde <= 0.05
        assert power_proportions(0.2, 0.2 + r.absolute_mde, 1_094, 1_094) == pytest.approx(0.8)
        assert r.relative_mde == pytest.approx(r.absolute_mde / 0.2)

    def test_less_searches_decreases(self):
        r = mde_proportions(0.20, 1_094, 1_094, alternative="less")
        p_t = 0.20 - r.absolute_mde
        assert power_proportions(0.2, p_t, 1_094, 1_094, alternative="less") == pytest.approx(0.8)

    def test_impossible_target_raises(self):
        with pytest.raises(ValueError, match="no change in the rate"):
            mde_proportions(0.5, 3, 3)

    def test_ride_hailing_example(self):
        """20,000 riders split 50/50 at a 35% request rate: about a 5% relative MDE."""
        r = mde_proportions(0.35, 10_000, 10_000)
        assert 0.045 < r.relative_mde < 0.055


# --- ratio metrics -----------------------------------------------------------------------


def clustered_arm(rng: np.random.Generator, n_units: int, rate_scale: float = 1.0):
    """Units with heterogeneous session counts and conversion rates (mean rate 1/3)."""
    sessions = rng.poisson(rng.gamma(0.7, 3.0 / 0.7, n_units)) + 1
    rates = np.clip(rng.beta(2.0, 4.0, n_units) * rate_scale, 0.0, 1.0)
    conversions = rng.binomial(sessions, rates)
    return conversions.astype(float), sessions.astype(float)


class TestRatioMetricPlanning:
    def test_unit_sd_reduces_to_sample_sd(self):
        y = np.random.default_rng(0).normal(size=500)
        est = ratio_estimate(y, np.ones_like(y))
        assert est.unit_standard_deviation == pytest.approx(np.std(y, ddof=1))

    def test_plan_from_pilot_then_detect(self):
        """Plan a per-session conversion test from a pilot's delta-method SD, then check
        the delta-method test reaches the planned power on fresh clustered data.

        Rates are independent of session counts, so the true ratio is the mean rate
        (1/3) and scaling rates by 1.05 moves it by exactly 1/60 (clipping at 1 is
        negligible for Beta(2, 4) · 1.05)."""
        rng = np.random.default_rng(11)
        pilot = ratio_estimate(*clustered_arm(rng, 200_000))
        assert pilot.ratio == pytest.approx(1 / 3, abs=4 * pilot.standard_error)
        plan = sample_size_means(pilot.unit_standard_deviation, 0.05 / 3)

        def replicate(rng):
            y_c, x_c = clustered_arm(rng, plan.n_control)
            y_t, x_t = clustered_arm(rng, plan.n_treatment, rate_scale=1.05)
            return delta_method_ratio_test(y_c, x_c, y_t, x_t)

        sim = simulate_aa(replicate, 1_000, seed=3)
        assert sim.false_positive_rate == pytest.approx(0.8, abs=mc_tolerance(0.8, 1_000, 4))
