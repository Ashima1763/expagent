"""Tests for the typed TestResult model and the shared inference helpers."""

import math

import pytest
from pydantic import ValidationError
from scipy import stats

from expagent.stats import Alternative, TestKind, TestResult
from expagent.stats._inference import interval, p_value, relative_lift_interval


def make_result(**overrides) -> TestResult:
    base = dict(
        test=TestKind.WELCH_T,
        metric="fare",
        alpha=0.05,
        n_control=100,
        n_treatment=100,
        control_estimate=10.0,
        treatment_estimate=11.0,
        absolute_effect=1.0,
        standard_error=0.4,
        statistic=2.5,
        df=190.0,
        p_value=0.013,
        ci_lower=0.21,
        ci_upper=1.79,
        relative_lift=0.1,
        relative_ci_lower=0.02,
        relative_ci_upper=0.18,
    )
    base.update(overrides)
    return TestResult(**base)


class TestTestResult:
    def test_properties(self):
        r = make_result()
        assert r.significant
        assert r.confidence_level == pytest.approx(0.95)
        assert r.ci == (0.21, 1.79)
        assert r.relative_ci == (0.02, 0.18)
        assert not make_result(p_value=0.2).significant
        assert not make_result(p_value=0.05).significant  # reject only when p < alpha

    def test_is_frozen(self):
        r = make_result()
        with pytest.raises(ValidationError):
            r.p_value = 0.5

    def test_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            make_result(power=0.8)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"alpha": 0.0},
            {"alpha": 1.0},
            {"p_value": 1.2},
            {"p_value": -0.1},
            {"standard_error": -1.0},
            {"df": 0.0},
            {"n_control": 0},
            {"ci_lower": 1.5},  # interval must contain the estimate
            {"relative_ci_upper": 0.05},  # relative interval must contain the lift
            {"relative_lift": None},  # lift and its interval go together
        ],
    )
    def test_validation(self, overrides):
        with pytest.raises(ValidationError):
            make_result(**overrides)

    def test_relative_fields_may_all_be_missing(self):
        r = make_result(relative_lift=None, relative_ci_lower=None, relative_ci_upper=None)
        assert r.relative_ci is None
        assert "diff +1" in r.summary()

    def test_json_round_trip_with_infinite_bound(self):
        r = make_result(
            alternative=Alternative.GREATER, ci_upper=math.inf, relative_ci_upper=math.inf
        )
        again = TestResult.model_validate_json(r.model_dump_json())
        assert again == r

    def test_summary(self):
        text = make_result().summary()
        assert text.startswith("fare: lift +10.00% (95% CI +2.00% to +18.00%)")
        assert "welch_t" in text and "significant at alpha = 0.05" in text
        one_sided = make_result(
            alternative=Alternative.GREATER, ci_upper=math.inf, relative_ci_upper=math.inf
        )
        assert "to +inf" in one_sided.summary()


class TestInferenceHelpers:
    @pytest.mark.parametrize("df", [None, 7.5, 40.0])
    def test_p_values_match_scipy(self, df):
        dist = stats.norm if df is None else stats.t(df)
        for z in (-2.7, -0.3, 0.0, 1.1, 3.2):
            assert p_value(z, Alternative.TWO_SIDED, df) == pytest.approx(2 * dist.sf(abs(z)))
            assert p_value(z, Alternative.GREATER, df) == pytest.approx(dist.sf(z))
            assert p_value(z, Alternative.LESS, df) == pytest.approx(dist.cdf(z))

    def test_textbook_quantiles(self):
        lo, hi = interval(0.0, 1.0, 0.05, Alternative.TWO_SIDED)
        assert hi == pytest.approx(1.959964, abs=1e-6) and lo == -hi
        lo, hi = interval(0.0, 1.0, 0.05, Alternative.GREATER)
        assert lo == pytest.approx(-1.644854, abs=1e-6) and hi == math.inf
        lo, hi = interval(0.0, 1.0, 0.05, Alternative.LESS)
        assert lo == -math.inf and hi == pytest.approx(1.644854, abs=1e-6)
        # t table: t_{0.975, 10} = 2.228
        assert interval(0.0, 1.0, 0.05, Alternative.TWO_SIDED, df=10)[1] == pytest.approx(
            2.228139, abs=1e-6
        )

    def test_relative_interval_on_log_scale(self):
        lift, lo, hi = relative_lift_interval(
            0.10, 0.13, 0.009, 0.0106, 0.05, Alternative.TWO_SIDED
        )
        assert lift == pytest.approx(0.3)
        se_log = math.sqrt((0.0106 / 0.13) ** 2 + (0.009 / 0.10) ** 2)
        assert lo == pytest.approx(1.3 * math.exp(-1.959964 * se_log) - 1, rel=1e-6)
        assert hi == pytest.approx(1.3 * math.exp(1.959964 * se_log) - 1, rel=1e-6)
        assert lo > -1  # the log scale keeps the interval inside (-1, inf)

    def test_relative_interval_undefined_for_non_positive_baseline(self):
        assert relative_lift_interval(0.0, 0.1, 0.01, 0.01, 0.05, Alternative.TWO_SIDED) is None
        assert relative_lift_interval(-1.0, 2.0, 0.1, 0.1, 0.05, Alternative.TWO_SIDED) is None
        assert relative_lift_interval(1.0, 0.0, 0.1, 0.1, 0.05, Alternative.TWO_SIDED) is None
