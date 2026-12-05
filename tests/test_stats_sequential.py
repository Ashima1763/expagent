"""Tests for group-sequential designs with alpha spending.

Reference values come from Jennison and Turnbull (2000), *Group Sequential Methods with
Applications to Clinical Trials*, and from the Lan–DeMets boundaries reported by standard
software (ldbounds, gsDesign). Everything is also checked against scipy's multivariate
normal CDF and against simulation.
"""

import math

import numpy as np
import pytest
from scipy import optimize, stats

import expagent.stats.sequential as seq
from expagent.stats import (
    Alternative,
    GroupSequentialDesign,
    SequentialDecision,
    SequentialStatus,
    SpendingFunction,
    alpha_spent,
    boundary_crossing_probabilities,
    group_sequential_design,
    inflation_factor,
    sample_size_means,
    sequential_power,
    sequential_test,
    two_proportion_ztest,
    welch_ttest,
    z_statistic,
)


def equal_fractions(k: int) -> list[float]:
    return [(i + 1) / k for i in range(k)]


def mvn_crossing_probability(bounds, fractions, drift=0.0, two_sided=True) -> float:
    """1 − P(no crossing) from scipy's multivariate normal CDF (Genz's algorithm)."""
    t = np.asarray(fractions)
    cov = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    mean = drift * np.sqrt(t)
    upper = np.asarray(bounds, dtype=float)
    lower = -upper if two_sided else np.full_like(upper, -np.inf)
    mvn = stats.multivariate_normal(mean=mean, cov=cov, abseps=1e-7, releps=1e-7)
    return 1.0 - float(mvn.cdf(upper, lower_limit=lower))


def simulate_z_paths(rng, fractions, n_paths, drift=0.0) -> np.ndarray:
    """Z_k = B(t_k) / √t_k for Brownian motion with drift, shape (n_paths, K)."""
    t = np.asarray(fractions)
    dt = np.diff(t, prepend=0.0)
    increments = rng.normal(drift * dt, np.sqrt(dt), size=(n_paths, t.size))
    return np.cumsum(increments, axis=1) / np.sqrt(t)


class TestAlphaSpent:
    @pytest.mark.parametrize("spending", list(SpendingFunction))
    def test_endpoints_and_monotone(self, spending):
        assert alpha_spent(0.0, 0.05, spending) == 0.0
        assert alpha_spent(1.0, 0.05, spending) == pytest.approx(0.05, abs=1e-15)
        values = [alpha_spent(t, 0.05, spending) for t in np.linspace(0.01, 1, 50)]
        assert np.all(np.diff(values) > 0)

    def test_closed_forms(self):
        z = stats.norm.isf(0.025)
        assert alpha_spent(0.25, 0.05) == pytest.approx(2 * stats.norm.sf(z / 0.5))
        pocock = 0.05 * math.log1p((math.e - 1) * 0.25)
        assert alpha_spent(0.25, 0.05, "pocock") == pytest.approx(pocock)

    def test_obrien_fleming_spends_less_early(self):
        for t in (0.1, 0.3, 0.5, 0.8):
            obf = alpha_spent(t, 0.05, SpendingFunction.OBRIEN_FLEMING)
            assert obf < alpha_spent(t, 0.05, SpendingFunction.POCOCK)

    @pytest.mark.parametrize("t", [-0.1, 1.1])
    def test_rejects_bad_fraction(self, t):
        with pytest.raises(ValueError):
            alpha_spent(t, 0.05)


class TestCrossingProbabilityEngine:
    @pytest.mark.parametrize(
        ("k", "expected"),
        [(1, 0.05), (2, 0.083), (3, 0.107), (4, 0.126), (5, 0.142), (10, 0.193),
         (20, 0.248), (50, 0.320)],
    )
    def test_naive_peeking_matches_textbook(self, k, expected):
        """Repeated testing at |z| ≥ 1.96 (Jennison and Turnbull, Table 1.1)."""
        total = boundary_crossing_probabilities([1.959964] * k, equal_fractions(k)).sum()
        assert total == pytest.approx(expected, abs=6e-4)

    @pytest.mark.parametrize(
        ("k", "pocock", "obrien_fleming"),
        [(2, 2.178, 1.977), (3, 2.289, 2.004), (4, 2.361, 2.024), (5, 2.413, 2.040),
         (10, 2.555, 2.087)],
    )
    def test_classical_constants_match_textbook(self, k, pocock, obrien_fleming):
        """Pocock C_P and O'Brien–Fleming C_B at two-sided 0.05 (J&T Tables 2.1, 2.3)."""
        t = equal_fractions(k)

        def total(bounds):
            return boundary_crossing_probabilities(bounds, t).sum() - 0.05

        c_p = optimize.brentq(lambda c: total([c] * k), 1.9, 3.0)
        c_b = optimize.brentq(lambda c: total([c / math.sqrt(x) for x in t]), 1.9, 3.0)
        assert c_p == pytest.approx(pocock, abs=6e-4)
        assert c_b == pytest.approx(obrien_fleming, abs=6e-4)

    @pytest.mark.parametrize("two_sided", [True, False])
    @pytest.mark.parametrize("drift", [0.0, 1.5, 3.0])
    def test_matches_multivariate_normal_cdf(self, two_sided, drift):
        fractions = [0.2, 0.45, 0.7, 1.0]
        bounds = [3.2, 2.6, 2.3, 2.1]
        ours = boundary_crossing_probabilities(
            bounds, fractions, drift=drift, two_sided=two_sided
        ).sum()
        assert ours == pytest.approx(
            mvn_crossing_probability(bounds, fractions, drift, two_sided), abs=2e-5
        )

    def test_per_look_probabilities_match_simulation(self):
        rng = np.random.default_rng(7)
        fractions = [0.25, 0.5, 0.75, 1.0]
        bounds = [2.5, 2.4, 2.3, 2.2]
        z = simulate_z_paths(rng, fractions, 400_000, drift=1.0)
        crossed = z >= np.asarray(bounds)
        first = np.where(crossed.any(axis=1), crossed.argmax(axis=1), -1)
        observed = np.array([(first == k).mean() for k in range(4)])
        expected = boundary_crossing_probabilities(bounds, fractions, drift=1.0, two_sided=False)
        se = np.sqrt(expected * (1 - expected) / z.shape[0])
        assert np.all(np.abs(observed - expected) < 4 * se)

    def test_grid_is_converged(self, monkeypatch):
        coarse = group_sequential_design(8).z_boundaries
        monkeypatch.setattr(seq, "_POINTS_PER_SD", 2 * seq._POINTS_PER_SD)
        monkeypatch.setattr(seq, "_MAX_STEP", seq._MAX_STEP / 2)
        fine = group_sequential_design(8).z_boundaries
        assert np.max(np.abs(np.subtract(coarse, fine))) < 1e-6

    def test_validation(self):
        with pytest.raises(ValueError, match="one boundary"):
            boundary_crossing_probabilities([2.0], [0.5, 1.0])
        with pytest.raises(ValueError, match="increasing"):
            boundary_crossing_probabilities([2.0, 2.0], [0.5, 0.5])
        with pytest.raises(ValueError, match="positive"):
            boundary_crossing_probabilities([2.0, -1.0], [0.5, 1.0])
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            boundary_crossing_probabilities([2.0], [1.2])


class TestGroupSequentialDesign:
    def test_obrien_fleming_five_looks_matches_published(self):
        """Lan–DeMets O'Brien–Fleming, 5 equal looks, two-sided 0.05."""
        design = group_sequential_design(5)
        assert design.z_boundaries == pytest.approx(
            [4.877, 3.357, 2.680, 2.290, 2.031], abs=6e-4
        )
        assert design.cumulative_alpha[-1] == pytest.approx(0.05)
        assert design.nominal_alpha[-1] == pytest.approx(2 * stats.norm.sf(2.031), abs=1e-4)

    def test_pocock_five_looks_matches_published(self):
        design = group_sequential_design(5, spending="pocock")
        assert design.z_boundaries == pytest.approx(
            [2.438, 2.427, 2.410, 2.397, 2.386], abs=6e-4
        )

    def test_two_sided_equals_one_sided_at_half_alpha(self):
        two = group_sequential_design(4, alpha=0.05)
        one = group_sequential_design(4, alpha=0.025, alternative="greater")
        assert two.z_boundaries == pytest.approx(one.z_boundaries, abs=1e-6)

    @pytest.mark.parametrize(
        ("alternative", "expected"), [("two-sided", 1.959964), ("greater", 1.644854)]
    )
    def test_single_look_is_fixed_horizon(self, alternative, expected):
        design = group_sequential_design(1, alternative=alternative)
        assert design.z_boundaries[0] == pytest.approx(expected, abs=1e-6)
        assert design.nominal_alpha[0] == pytest.approx(0.05)

    @pytest.mark.parametrize("spending", list(SpendingFunction))
    @pytest.mark.parametrize("alternative", ["two-sided", "greater"])
    def test_spends_exactly_alpha_per_look(self, spending, alternative):
        fractions = [0.15, 0.4, 0.55, 0.8, 1.0]
        design = group_sequential_design(
            fractions, alpha=0.05, alternative=alternative, spending=spending
        )
        probs = boundary_crossing_probabilities(
            design.z_boundaries, fractions, two_sided=design.two_sided
        )
        assert np.cumsum(probs) == pytest.approx(design.cumulative_alpha, abs=1e-9)
        assert mvn_crossing_probability(
            design.z_boundaries, fractions, two_sided=design.two_sided
        ) == pytest.approx(0.05, abs=2e-5)

    def test_obrien_fleming_boundaries_decrease_and_end_near_fixed(self):
        design = group_sequential_design(10)
        assert np.all(np.diff(design.z_boundaries) < 0)
        assert 1.96 < design.z_boundaries[-1] < 2.1

    def test_earlier_boundaries_do_not_depend_on_later_looks(self):
        """The Lan–DeMets property that makes unplanned look times safe."""
        so_far = group_sequential_design([0.3, 0.55])
        full = group_sequential_design([0.3, 0.55, 0.8, 1.0])
        assert so_far.z_boundaries == pytest.approx(full.z_boundaries[:2], abs=1e-9)
        assert not so_far.is_complete and full.is_complete

    def test_many_looks_is_fast_and_valid(self):
        design = group_sequential_design(28)  # daily looks over four weeks
        assert design.n_looks == 28
        assert design.z_boundaries[0] > 10
        probs = boundary_crossing_probabilities(design.z_boundaries, design.information_fractions)
        assert probs.sum() == pytest.approx(0.05, abs=1e-8)

    def test_frame_summary_and_round_trip(self):
        design = group_sequential_design(3)
        frame = design.to_frame()
        assert list(frame.columns) == [
            "look", "information_fraction", "z_boundary", "nominal_alpha", "cumulative_alpha"
        ]
        assert frame["look"].tolist() == [1, 2, 3]
        assert "3-look obrien_fleming" in design.summary()
        again = GroupSequentialDesign.model_validate_json(design.model_dump_json())
        assert again == design

    @pytest.mark.parametrize(
        "looks", [0, [], [0.5, 0.4], [0.0, 1.0], [0.5, 1.5], [0.5, float("nan")]]
    )
    def test_rejects_bad_looks(self, looks):
        with pytest.raises(ValueError):
            group_sequential_design(looks)

    def test_rejects_inconsistent_model(self):
        with pytest.raises(ValueError, match="one value per"):
            GroupSequentialDesign(
                alpha=0.05,
                information_fractions=(0.5, 1.0),
                z_boundaries=(2.0,),
                cumulative_alpha=(0.01, 0.05),
                nominal_alpha=(0.04, 0.05),
            )


class TestPeekingControl:
    """The point of the module: peeking with these boundaries keeps the error at alpha."""

    def test_brownian_paths(self):
        rng = np.random.default_rng(11)
        z = simulate_z_paths(rng, equal_fractions(5), 200_000)
        naive = (np.abs(z) >= 1.959964).any(axis=1).mean()
        assert naive == pytest.approx(0.142, abs=0.003)
        for spending in SpendingFunction:
            bounds = group_sequential_design(5, spending=spending).z_boundaries
            rate = (np.abs(z) >= np.asarray(bounds)).any(axis=1).mean()
            assert rate == pytest.approx(0.05, abs=4 * math.sqrt(0.05 * 0.95 / 200_000))

    def test_welch_tests_on_skewed_data_with_daily_looks(self):
        """A/A with 10 looks on exponential data, analysed with the toolkit's Welch test."""
        rng = np.random.default_rng(2026)
        looks, per_look, n_sims = 10, 40, 2_000
        designs = {s: group_sequential_design(looks, spending=s) for s in SpendingFunction}
        naive_hits = 0
        hits = dict.fromkeys(SpendingFunction, 0)
        for _ in range(n_sims):
            c = rng.exponential(1.0, looks * per_look)
            t = rng.exponential(1.0, looks * per_look)
            results = [
                welch_ttest(c[: (k + 1) * per_look], t[: (k + 1) * per_look])
                for k in range(looks)
            ]
            naive_hits += any(r.p_value < 0.05 for r in results)
            for s, design in designs.items():
                hits[s] += sequential_test(results, design).reject
        assert naive_hits / n_sims > 0.15  # textbook: 19.3% for 10 looks
        for s in SpendingFunction:
            assert stats.binomtest(hits[s], n_sims, 0.05).pvalue > 0.01, (s, hits[s])

    def test_unplanned_look_times(self):
        """Looks at irregular times, with the design rebuilt from the observed fractions."""
        rng = np.random.default_rng(5)
        fractions = [0.12, 0.3, 0.33, 0.61, 0.9, 1.0]
        design = group_sequential_design(fractions)
        z = simulate_z_paths(rng, fractions, 200_000)
        rate = (np.abs(z) >= np.asarray(design.z_boundaries)).any(axis=1).mean()
        assert rate == pytest.approx(0.05, abs=4 * math.sqrt(0.05 * 0.95 / 200_000))


class TestPowerAndInflation:
    def test_power_at_zero_drift_is_alpha(self):
        design = group_sequential_design(4)
        assert sequential_power(design, 0.0) == pytest.approx(0.05, abs=1e-9)

    def test_single_look_power_is_textbook(self):
        design = group_sequential_design(1)
        theta = stats.norm.isf(0.025) + stats.norm.isf(0.2)
        expected = stats.norm.sf(1.959964 - theta) + stats.norm.cdf(-1.959964 - theta)
        assert sequential_power(design, theta) == pytest.approx(expected, abs=1e-6)

    def test_inflation_factors(self):
        obf = inflation_factor(group_sequential_design(5), power=0.8)
        pocock = inflation_factor(group_sequential_design(5, spending="pocock"), power=0.8)
        assert 1.0 < obf < 1.04 < 1.15 < pocock < 1.3
        assert inflation_factor(group_sequential_design(1)) == pytest.approx(1.0, abs=1e-8)

    @pytest.mark.parametrize("spending", list(SpendingFunction))
    def test_inflated_design_reaches_target_power(self, spending):
        rng = np.random.default_rng(3)
        design = group_sequential_design(5, spending=spending)
        theta_fixed = stats.norm.isf(0.025) + stats.norm.isf(0.2)
        theta = theta_fixed * math.sqrt(inflation_factor(design, power=0.8))
        z = simulate_z_paths(rng, design.information_fractions, 200_000, drift=theta)
        power = (np.abs(z) >= np.asarray(design.z_boundaries)).any(axis=1).mean()
        assert power == pytest.approx(0.8, abs=4 * math.sqrt(0.8 * 0.2 / 200_000))
        # Without the inflation the sequential design is underpowered.
        assert sequential_power(design, theta_fixed) < 0.8

    def test_end_to_end_with_sample_size_calculator(self):
        """Plan d = 0.2 at 80% power, inflate for 5 OBF looks, run Welch tests at each look."""
        rng = np.random.default_rng(99)
        design = group_sequential_design(5)
        n_fixed = sample_size_means(1.0, 0.2).n_control
        n_max = math.ceil(n_fixed * inflation_factor(design))
        looks_n = [math.ceil(t * n_max) for t in design.information_fractions]
        n_sims, rejected, units_used = 1_000, 0, []
        for _ in range(n_sims):
            c = rng.normal(0.0, 1.0, n_max)
            t = rng.normal(0.2, 1.0, n_max)
            results = []
            for n in looks_n:
                results.append(welch_ttest(c[:n], t[:n]))
                decision = sequential_test(results, design)
                if decision.status is not SequentialStatus.CONTINUE:
                    break
            rejected += decision.reject
            units_used.append(looks_n[len(results) - 1])
        assert rejected / n_sims == pytest.approx(0.8, abs=0.04)
        # Early stopping: the average test uses well under the maximum sample.
        assert np.mean(units_used) < 0.85 * n_max

    def test_validation(self):
        with pytest.raises(ValueError, match="t = 1"):
            inflation_factor(group_sequential_design([0.5, 0.8]))
        with pytest.raises(ValueError, match="power"):
            inflation_factor(group_sequential_design(3), power=1.0)


class TestSequentialTest:
    design = group_sequential_design(4)  # boundaries ≈ 4.33, 2.96, 2.36, 2.01

    def test_continue_then_reject(self):
        d = sequential_test([1.0], self.design)
        assert d.status is SequentialStatus.CONTINUE and d.stopped_at_look is None
        d = sequential_test([1.0, 2.5, 3.0], self.design)
        assert d.status is SequentialStatus.REJECT and d.stopped_at_look == 3
        assert d.reject
        assert "REJECT H0 at look 3/4" in d.summary()

    def test_first_crossing_wins(self):
        d = sequential_test([5.0, 0.1, 0.1], self.design)
        assert d.stopped_at_look == 1
        assert [lk.crossed for lk in d.looks] == [True, False, False]

    def test_negative_effects_cross_two_sided(self):
        assert sequential_test([-4.5], self.design).reject

    def test_fail_to_reject_at_final_look(self):
        d = sequential_test([0.5, 1.0, 1.5, 1.99], self.design)
        assert d.status is SequentialStatus.FAIL_TO_REJECT
        assert "FAIL TO REJECT" in d.summary()

    def test_incomplete_design_never_fails_to_reject(self):
        partial = group_sequential_design([0.25, 0.5])
        assert sequential_test([0.1, 0.2], partial).status is SequentialStatus.CONTINUE

    def test_one_sided_directions(self):
        greater = group_sequential_design(2, alpha=0.025, alternative="greater")
        less = group_sequential_design(2, alpha=0.025, alternative=Alternative.LESS)
        assert sequential_test([0.0, 2.5], greater).reject
        assert not sequential_test([0.0, -2.5], greater).reject
        assert sequential_test([0.0, -2.5], less).reject
        assert not sequential_test([0.0, 2.5], less).reject

    def test_accepts_test_results(self):
        rng = np.random.default_rng(1)
        r = welch_ttest(rng.normal(0, 1, 30), rng.normal(1.5, 1, 30))
        d = sequential_test([r], group_sequential_design(1))
        assert d.reject == r.significant

    def test_z_statistic_preserves_p_value(self):
        rng = np.random.default_rng(4)
        r = welch_ttest(rng.normal(0, 1, 8), rng.normal(1, 1, 8))
        z = z_statistic(r)
        assert abs(z) < abs(r.statistic)  # small df: t is heavier-tailed
        assert 2 * stats.norm.sf(abs(z)) == pytest.approx(r.p_value, rel=1e-9)
        assert math.copysign(1, z) == math.copysign(1, r.statistic)
        zr = two_proportion_ztest(100, 1000, 130, 1000)
        assert z_statistic(zr) == zr.statistic
        assert z_statistic(1.5) == 1.5
        with pytest.raises(ValueError):
            z_statistic(float("nan"))

    def test_validation(self):
        with pytest.raises(ValueError, match="at least one"):
            sequential_test([], self.design)
        with pytest.raises(ValueError, match="design has 4"):
            sequential_test([0.0] * 5, self.design)

    def test_json_round_trip(self):
        d = sequential_test([1.0, 3.5], self.design)
        again = SequentialDecision.model_validate_json(d.model_dump_json())
        assert again == d
