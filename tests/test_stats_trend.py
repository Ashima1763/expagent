"""Tests for daily lifts and the early-vs-late (novelty) test."""

import math

import numpy as np
import pytest
from scipy import stats

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    TreatmentEffect,
    simulate,
)
from expagent.stats import (
    DailyLift,
    UnitMoments,
    daily_lift,
    lift_trend,
    lift_trend_from_moments,
    ratio_estimate,
    unit_totals,
)
from expagent.warehouse import Warehouse, default_catalog, fetch_daily_moments


def moments(num: np.ndarray, den: np.ndarray) -> UnitMoments:
    return UnitMoments(
        n_units=len(num),
        sum_numerator=float(num.sum()),
        sum_denominator=float(den.sum()),
        sum_numerator_sq=float((num**2).sum()),
        sum_denominator_sq=float((den**2).sum()),
        sum_cross=float((num * den).sum()),
    )


def synthetic(log_ratios, ses) -> list[DailyLift]:
    return [
        DailyLift(
            day=d,
            n_control=100,
            n_treatment=100,
            control=1.0,
            treatment=math.exp(y),
            log_ratio=y,
            se_log_ratio=s,
        )
        for d, (y, s) in enumerate(zip(log_ratios, ses, strict=True))
    ]


class TestDailyLift:
    def test_matches_pandas_ratio_estimates(self):
        rng = np.random.default_rng(3)
        den_c, den_t = rng.integers(1, 5, 400), rng.integers(1, 5, 380)
        num_c, num_t = rng.binomial(den_c, 0.3), rng.binomial(den_t, 0.33)
        lift = daily_lift(4, moments(num_c, den_c), moments(num_t, den_t))
        c, t = ratio_estimate(num_c, den_c), ratio_estimate(num_t, den_t)
        assert lift.day == 4 and (lift.n_control, lift.n_treatment) == (400, 380)
        assert lift.log_ratio == pytest.approx(math.log(t.ratio / c.ratio), rel=1e-12)
        expected_se = math.hypot(c.standard_error / c.ratio, t.standard_error / t.ratio)
        assert lift.se_log_ratio == pytest.approx(expected_se, rel=1e-9)
        assert lift.relative_lift == pytest.approx(t.ratio / c.ratio - 1, rel=1e-12)

    def test_needs_positive_ratios(self):
        zeros = moments(np.zeros(10), np.ones(10))
        some = moments(np.ones(10), np.full(10, 2.0))
        with pytest.raises(ValueError, match="positive ratios"):
            daily_lift(0, zeros, some)


class TestLiftTrend:
    def test_contrast_and_slope_by_hand(self):
        y = np.array([0.10, 0.08, 0.06, 0.03, 0.02, 0.02, 0.01])
        se = np.array([0.02, 0.02, 0.03, 0.02, 0.025, 0.02, 0.03])
        trend = lift_trend(synthetic(y, se), early_days=3, alpha=0.05)

        w = 1 / se**2
        early = np.sum(w[:3] * y[:3]) / np.sum(w[:3])
        late = np.sum(w[3:] * y[3:]) / np.sum(w[3:])
        z = (early - late) / math.sqrt(1 / np.sum(w[:3]) + 1 / np.sum(w[3:]))
        assert trend.z == pytest.approx(z, rel=1e-12)
        assert trend.p_value == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-12)
        assert trend.early_lift == pytest.approx(math.expm1(early))
        assert trend.late_lift == pytest.approx(math.expm1(late))

        coef, cov = np.polyfit(np.arange(7), y, 1, w=1 / se, cov="unscaled")
        assert trend.slope == pytest.approx(coef[0], rel=1e-10)
        assert trend.slope_se == pytest.approx(math.sqrt(cov[0, 0]), rel=1e-8)
        assert trend.fading and trend.summary().startswith("FADING LIFT")

    def test_order_does_not_matter(self):
        lifts = synthetic([0.05, 0.04, 0.01, 0.0, 0.01], [0.01] * 5)
        assert lift_trend(lifts[::-1]).z == lift_trend(lifts).z

    def test_fading_needs_movement_towards_zero(self):
        growing = lift_trend(synthetic([0.01] * 3 + [0.08] * 5, [0.01] * 8), alpha=0.05)
        assert growing.changing and not growing.fading
        assert growing.summary().startswith("CHANGING LIFT")
        recovering = lift_trend(synthetic([-0.08] * 3 + [-0.01] * 5, [0.01] * 8))
        assert recovering.fading
        flat = lift_trend(synthetic([0.03] * 8, [0.01] * 8))
        assert not flat.changing and flat.p_value == pytest.approx(1.0)

    def test_constant_offset_does_not_change_the_test(self):
        """A persistent arm imbalance shifts every day equally and cancels."""
        y = np.array([0.06, 0.05, 0.03, 0.02, 0.02, 0.01])
        base = lift_trend(synthetic(y, [0.01] * 6))
        shifted = lift_trend(synthetic(y + 0.04, [0.01] * 6))
        assert shifted.z == pytest.approx(base.z, rel=1e-12)
        assert shifted.slope == pytest.approx(base.slope, rel=1e-9)

    def test_calibrated_under_a_constant_lift(self):
        """4,000 null series with a shared random offset reject at about alpha."""
        rng = np.random.default_rng(11)
        n_days, reps, alpha = 14, 4_000, 0.05
        se = rng.uniform(0.01, 0.03, n_days)
        rejections = 0
        for _ in range(reps):
            offset = rng.normal(0, 0.02)  # the same chance imbalance on every day
            y = 0.02 + offset + rng.normal(0, se)
            rejections += lift_trend(synthetic(y, se), alpha=alpha).changing
        check = stats.binomtest(rejections, reps, alpha)
        assert check.pvalue > 0.001, rejections / reps

    def test_detects_exponential_decay(self):
        rng = np.random.default_rng(5)
        days = np.arange(14)
        truth = np.log1p(0.02 * (1 + 4 * 2.0 ** (-days / 2)))
        se = np.full(14, 0.01)
        hits = sum(lift_trend(synthetic(truth + rng.normal(0, se), se)).fading for _ in range(500))
        assert hits / 500 > 0.8

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(alpha=0), "alpha"),
            (dict(early_days=0), "early_days"),
            (dict(early_days=5), "at least 7 days"),
        ],
    )
    def test_invalid_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            lift_trend(synthetic([0.01] * 6, [0.01] * 6), **kwargs)

    def test_duplicate_days(self):
        lifts = synthetic([0.01] * 6, [0.01] * 6)
        lifts[1] = lifts[1].model_copy(update={"day": 0})
        with pytest.raises(ValueError, match="duplicate"):
            lift_trend(lifts)


def scenario(novelty: bool, seed: int = 1) -> ExperimentScenario:
    return ExperimentScenario(
        name=f"trend-{'novelty' if novelty else 'clean'}-{seed}",
        hypothesis="A new home screen increases requests.",
        primary_metric=Metric.RIDE_REQUESTED,
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.02),),
        pathologies=Pathologies(
            novelty=NoveltyConfig(enabled=novelty, initial_multiplier=8.0, half_life_days=2.0)
        ),
        marketplace=MarketplaceConfig(n_riders=40_000, n_drivers=4_000, n_days=14),
        seed=seed,
    )


@pytest.fixture(scope="module")
def trends():
    """Lift trends for a novelty experiment and its clean twin, read through SQL."""
    metric = default_catalog().get("ride_requested")
    out = {}
    with Warehouse() as wh:
        results = {}
        for novelty in (True, False):
            result = simulate(scenario(novelty))
            wh.load(result)
            results[novelty] = result
        with wh.sql_tool() as tool:
            for novelty, result in results.items():
                daily = fetch_daily_moments(tool, metric, result.scenario.name)
                out[novelty] = (lift_trend_from_moments(daily), result)
    return out


class TestOnSimulatedExperiments:
    def test_warehouse_daily_lifts_match_pandas(self, trends):
        trend, result = trends[True]
        sessions = result.sessions
        for lift in trend.days[:3]:
            day = sessions[sessions["day"] == lift.day]
            totals = unit_totals(day, "ride_requested")
            arms = {
                v: ratio_estimate(g["numerator"], g["denominator"])
                for v, g in totals.groupby("variant")
            }
            assert lift.control == pytest.approx(arms["control"].ratio, rel=1e-12)
            assert lift.treatment == pytest.approx(arms["treatment"].ratio, rel=1e-12)
            assert lift.n_control == arms["control"].n_units

    def test_novelty_is_flagged_and_the_clean_twin_is_not(self, trends):
        novelty, _ = trends[True]
        clean, _ = trends[False]
        assert len(novelty.days) == 14
        assert novelty.fading and novelty.early_lift > 3 * novelty.late_lift
        assert not clean.changing
        # The late window is close to the 2% long-run lift.
        assert novelty.late_ci_lower < 0.035 and novelty.late_ci_upper > 0.02

