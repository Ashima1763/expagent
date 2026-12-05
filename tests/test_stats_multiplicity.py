"""Tests for the Bonferroni, Holm and Benjamini–Hochberg corrections."""

import numpy as np
import pytest
from scipy import stats

from expagent.stats import (
    CorrectionMethod,
    MultipleTestingResult,
    adjust_p_values,
    benjamini_hochberg,
    bonferroni,
    holm,
    welch_ttest,
)

#: The worked example in Benjamini and Hochberg (1995), section 4.
BH_1995 = [
    0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
    0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0000,
]


class TestWorkedExamples:
    def test_benjamini_hochberg_1995_example(self):
        """BH at q = 0.05 rejects the 4 smallest; Bonferroni (and Holm) only 3."""
        assert benjamini_hochberg(BH_1995).n_rejected == 4
        assert bonferroni(BH_1995).n_rejected == 3
        assert holm(BH_1995).n_rejected == 3

    def test_hand_worked_adjustments(self):
        p = [0.01, 0.04, 0.03, 0.005]
        assert bonferroni(p).adjusted_p_values == pytest.approx([0.04, 0.16, 0.12, 0.02])
        # Holm: sorted 0.005·4, 0.01·3, 0.03·2, 0.04·1 → 0.02, 0.03, 0.06, max(0.06, 0.04).
        assert holm(p).adjusted_p_values == pytest.approx([0.03, 0.06, 0.06, 0.02])
        # BH: sorted 0.005·4/1, 0.01·4/2, 0.03·4/3, 0.04·4/4 → 0.02, 0.02, 0.04, 0.04.
        assert benjamini_hochberg(p).adjusted_p_values == pytest.approx([0.02, 0.04, 0.04, 0.02])
        assert holm(p).rejected == (True, False, False, True)
        assert benjamini_hochberg(p).rejected == (True, True, True, True)

    def test_rejection_is_inclusive_at_alpha(self):
        """Bonferroni rejects p = alpha / m exactly, as in the textbook rule p ≤ alpha / m."""
        assert bonferroni([0.025, 0.5]).rejected == (True, False)

    @pytest.mark.parametrize("method", list(CorrectionMethod))
    def test_single_hypothesis_is_unchanged(self, method):
        r = adjust_p_values([0.031], method=method)
        assert r.adjusted_p_values == (0.031,)
        assert r.rejected == (True,)


class TestAgainstScipy:
    @pytest.mark.parametrize("seed", range(5))
    def test_bh_matches_false_discovery_control(self, seed):
        rng = np.random.default_rng(seed)
        p = np.concatenate([rng.uniform(size=30), rng.uniform(0, 0.01, size=10)])
        p[5] = p[6]  # include a tie
        ours = benjamini_hochberg(p).adjusted_p_values
        assert ours == pytest.approx(stats.false_discovery_control(p, method="bh"), abs=1e-12)


class TestProperties:
    @pytest.mark.parametrize("seed", range(10))
    def test_ordering_between_methods(self, seed):
        p = np.random.default_rng(seed).beta(0.5, 2.0, size=25)
        bon = np.array(bonferroni(p).adjusted_p_values)
        hol = np.array(holm(p).adjusted_p_values)
        bh = np.array(benjamini_hochberg(p).adjusted_p_values)
        assert np.all(p <= bh + 1e-15)
        assert np.all(bh <= hol + 1e-15)  # BH is never more conservative than Holm
        assert np.all(hol <= bon + 1e-15)  # Holm is never more conservative than Bonferroni
        assert np.all(bon <= 1.0)
        # Adjusted p-values keep the order of the raw ones.
        order = np.argsort(p)
        for adj in (bon, hol, bh):
            assert np.all(np.diff(adj[order]) >= -1e-15)

    def test_order_is_preserved(self):
        r = holm({"b": 0.2, "a": 0.001, "c": 0.04})
        assert r.labels == ("b", "a", "c")
        assert r.p_values == (0.2, 0.001, 0.04)
        assert r.rejected_labels == ("a",)


class TestInputsAndResult:
    def test_accepts_test_results_and_uses_metric_labels(self):
        rng = np.random.default_rng(0)
        strong = welch_ttest(rng.normal(0, 1, 200), rng.normal(0.5, 1, 200), metric="rides")
        null = welch_ttest(rng.normal(0, 1, 200), rng.normal(0, 1, 200), metric="fare")
        r = holm([strong, null])
        assert r.labels == ("rides", "fare")
        assert r.p_values == (strong.p_value, null.p_value)
        assert r.rejected_labels == ("rides",)

    def test_default_labels_and_mixed_inputs(self):
        rng = np.random.default_rng(1)
        unlabelled = welch_ttest(rng.normal(0, 1, 50), rng.normal(0, 1, 50))
        r = bonferroni([0.01, unlabelled])
        assert r.labels == ("H1", "H2")

    def test_method_from_string_and_frame(self):
        r = adjust_p_values([0.01, 0.2], method="benjamini_hochberg", alpha=0.1)
        assert r.method is CorrectionMethod.BENJAMINI_HOCHBERG
        assert r.method.controls == "FDR" and CorrectionMethod.HOLM.controls == "FWER"
        frame = r.to_frame()
        assert list(frame.columns) == ["label", "p_value", "adjusted_p_value", "rejected"]
        assert frame["rejected"].tolist() == [True, False]
        assert r.summary() == "benjamini_hochberg (FDR at 0.1): 1 of 2 rejected (H1)"
        assert MultipleTestingResult.model_validate_json(r.model_dump_json()) == r

    @pytest.mark.parametrize("bad", [[], [0.5, 1.2], [-0.1], [float("nan")]])
    def test_rejects_bad_p_values(self, bad):
        with pytest.raises(ValueError):
            holm(bad)

    def test_rejects_bad_alpha_and_method(self):
        with pytest.raises(ValueError):
            holm([0.1], alpha=0.0)
        with pytest.raises(ValueError):
            adjust_p_values([0.1], method="sidak")


def _simulate_families(rng, n_sims, n_null, n_alt, shift, rho=0.0):
    """z-tests for families of hypotheses; the first ``n_null`` are true nulls."""
    m = n_null + n_alt
    common = rng.normal(size=(n_sims, 1))
    z = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.normal(size=(n_sims, m))
    z[:, n_null:] += shift
    return 2 * stats.norm.sf(np.abs(z))


def _error_rates(p, n_null, method, alpha=0.05):
    """(FWER, FDR, average power) of ``method`` over simulated families."""
    any_false, fdp, power = [], [], []
    for row in p:
        rejected = np.array(adjust_p_values(row, method=method, alpha=alpha).rejected)
        false = rejected[:n_null].sum()
        any_false.append(false > 0)
        fdp.append(false / max(1, rejected.sum()))
        if rejected.size > n_null:
            power.append(rejected[n_null:].mean())
    return np.mean(any_false), np.mean(fdp), np.mean(power) if power else 0.0


class TestErrorControlBySimulation:
    n_sims = 4_000

    def test_global_null_fwer(self):
        rng = np.random.default_rng(10)
        p = _simulate_families(rng, self.n_sims, n_null=10, n_alt=0, shift=0.0)
        uncorrected = (p < 0.05).any(axis=1).mean()
        assert uncorrected == pytest.approx(1 - 0.95**10, abs=0.03)  # about 40%
        for method in CorrectionMethod:
            fwer, _, _ = _error_rates(p, 10, method)
            # Exact for independent tests: 1 − (1 − 0.05/10)^10 = 0.0489 for Bonferroni and
            # Holm; under the global null BH's FDR equals its FWER, which is exactly 0.05.
            expected = 0.05 if method is CorrectionMethod.BENJAMINI_HOCHBERG else 1 - 0.995**10
            assert stats.binomtest(round(fwer * self.n_sims), self.n_sims, expected).pvalue > 0.01

    def test_mixed_family_fdr_and_power(self):
        rng = np.random.default_rng(20)
        p = _simulate_families(rng, self.n_sims, n_null=15, n_alt=5, shift=3.0)
        fwer_holm, _, power_holm = _error_rates(p, 15, CorrectionMethod.HOLM)
        _, _, power_bon = _error_rates(p, 15, CorrectionMethod.BONFERRONI)
        _, fdr_bh, power_bh = _error_rates(p, 15, CorrectionMethod.BENJAMINI_HOCHBERG)
        assert fwer_holm <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / self.n_sims)
        # BH's FDR is exactly (m0 / m) · q = 0.0375 for independent tests.
        assert fdr_bh == pytest.approx(0.75 * 0.05, abs=0.006)
        assert power_bon <= power_holm < power_bh

    def test_bh_controls_fdr_under_positive_correlation(self):
        """Metrics from one experiment are positively correlated; BH still holds (PRDS)."""
        rng = np.random.default_rng(30)
        p = _simulate_families(rng, self.n_sims, n_null=15, n_alt=5, shift=3.0, rho=0.5)
        _, fdr_bh, _ = _error_rates(p, 15, CorrectionMethod.BENJAMINI_HOCHBERG)
        assert fdr_bh <= 0.05
