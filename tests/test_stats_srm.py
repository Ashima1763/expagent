"""Tests for the sample ratio mismatch (SRM) check."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    Unit,
    load_scenario,
    simulate,
)
from expagent.stats import (
    SRM_THRESHOLD,
    SRMResult,
    srm_check,
    srm_check_from_assignments,
    summarise_p_values,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios" / "examples"


class TestSrmCheck:
    def test_hand_worked(self):
        """5,050 vs 4,950 against 50/50: χ² = 2 · 50² / 5,000 = 1 and P(χ²₁ > 1) = 0.3173."""
        r = srm_check(5_050, 4_950)
        assert r.statistic == pytest.approx(1.0)
        assert r.p_value == pytest.approx(0.31731, abs=1e-5)
        assert r.observed_treatment_share == pytest.approx(0.495)
        assert r.n_total == 10_000
        assert not r.mismatch

    @pytest.mark.parametrize(
        ("n_c", "n_t", "share"),
        [(5_000, 5_000, 0.5), (4_890, 5_110, 0.5), (812, 188, 0.2), (30_100, 69_900, 0.7)],
    )
    def test_matches_scipy_chisquare(self, n_c, n_t, share):
        n = n_c + n_t
        expected = stats.chisquare([n_c, n_t], [n * (1 - share), n * share])
        r = srm_check(n_c, n_t, expected_treatment_share=share)
        assert r.statistic == pytest.approx(expected.statistic)
        assert r.p_value == pytest.approx(expected.pvalue)

    def test_close_to_exact_binomial_test(self):
        r = srm_check(5_100, 4_900)
        assert r.p_value == pytest.approx(stats.binomtest(4_900, 10_000, 0.5).pvalue, abs=2e-3)

    def test_default_threshold_and_flag(self):
        assert SRM_THRESHOLD == 0.001
        r = srm_check(5_200, 4_800)  # p ≈ 6e-5
        assert r.threshold == SRM_THRESHOLD
        assert r.mismatch
        assert "SRM DETECTED" in r.summary()
        assert not srm_check(5_200, 4_800, threshold=1e-6).mismatch

    def test_sensitivity_grows_with_sample_size(self):
        """A 50.5/49.5 split is noise at 10,000 units and a clear SRM at 1,000,000."""
        assert not srm_check(4_950, 5_050).mismatch
        assert srm_check(495_000, 505_000).mismatch

    def test_null_false_positive_rate(self):
        """Binomial assignment under the planned split rejects at the nominal rate."""
        rng = np.random.default_rng(4)
        n = 20_000
        n_t = rng.binomial(n, 0.3, size=20_000)
        p = [srm_check(n - k, k, expected_treatment_share=0.3).p_value for k in n_t]
        aa = summarise_p_values(p, alpha=0.05)
        assert aa.is_calibrated()
        assert aa.fpr_ci_lower < 0.05 < aa.fpr_ci_upper

    def test_round_trip(self):
        r = srm_check(812, 188, expected_treatment_share=0.2)
        assert SRMResult.model_validate_json(r.model_dump_json()) == r

    @pytest.mark.parametrize(
        ("args", "kwargs", "match"),
        [
            ((-1, 10), {}, "n_control"),
            ((10, 2.5), {}, "n_treatment"),
            ((0, 0), {}, "no units"),
            ((10, 10), {"expected_treatment_share": 1.0}, "expected_treatment_share"),
            ((10, 10), {"threshold": 0.0}, "threshold"),
        ],
    )
    def test_validation(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            srm_check(*args, **kwargs)


class TestFromAssignments:
    def test_counts_labels(self):
        df = pd.DataFrame({"unit_id": range(5), "variant": ["control"] * 3 + ["treatment"] * 2})
        r = srm_check_from_assignments(df)
        assert (r.n_control, r.n_treatment) == (3, 2)

    def test_custom_labels_and_column(self):
        df = pd.DataFrame({"arm": ["A", "B", "B", "A"]})
        r = srm_check_from_assignments(
            df, variant_column="arm", control_label="A", treatment_label="B"
        )
        assert (r.n_control, r.n_treatment) == (2, 2)

    def test_validation(self):
        with pytest.raises(ValueError, match="no 'variant' column"):
            srm_check_from_assignments(pd.DataFrame({"arm": ["control"]}))
        with pytest.raises(ValueError, match="unexpected variant"):
            srm_check_from_assignments(pd.DataFrame({"variant": ["control", "holdout"]}))
        dup = pd.DataFrame({"unit_id": [1, 1], "variant": ["control", "treatment"]})
        with pytest.raises(ValueError, match="duplicate unit_id"):
            srm_check_from_assignments(dup)

    @pytest.mark.parametrize(
        ("name", "flagged"),
        [
            ("surge_banner_srm", True),
            ("referral_reward_clean", False),
            ("rider_discount_spillover", False),
            ("home_screen_redesign_novelty", False),
        ],
    )
    def test_example_scenarios(self, name, flagged):
        scenario = load_scenario(EXAMPLES / f"{name}.yaml")
        result = simulate(scenario)
        r = srm_check_from_assignments(
            result.assignments, expected_treatment_share=scenario.treatment_share
        )
        assert r.mismatch == flagged, r.summary()

    def test_switchback_design_is_balanced_exactly(self):
        """City-day clusters use complete randomization, so the split is exact."""
        scenario = ExperimentScenario(
            name="switchback",
            hypothesis="h",
            unit=Unit.CITY_DAY,
            primary_metric=Metric.RIDE_COMPLETED,
            marketplace=MarketplaceConfig(n_riders=2_000, n_drivers=200, n_cities=4, n_days=14),
        )
        r = srm_check_from_assignments(simulate(scenario).assignments)
        assert r.n_total == 56
        assert r.statistic == 0.0
        assert r.p_value == 1.0
