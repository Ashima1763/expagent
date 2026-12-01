"""Tests for the injected pathologies: SRM, novelty, spillover and weekly seasonality.

Two kinds of test for each pathology:

* unit tests of the pure function in ``expagent.simulator.pathologies``;
* detection tests on simulated data, showing that the pathology leaves the footprint an
  analyst (or the Critic agent) would look for, and that the ground truth is unchanged.

Several tests compare a scenario with its *clean twin* (same seed, pathology off). The
simulator's random streams are independent per stage, so the twins share populations,
sessions and assignment, and any difference is caused by the pathology alone.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    SeasonalityConfig,
    SpilloverConfig,
    SRMConfig,
    TreatmentEffect,
    Unit,
    Variant,
    load_scenario,
    realised_lifts,
    simulate,
)
from expagent.simulator.pathologies import (
    misassign,
    novelty_multiplier,
    seasonality_multiplier,
    spillover_factor,
    treated_share_by_cell,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios" / "examples"

SMALL = MarketplaceConfig(n_riders=3_000, n_drivers=300, n_cities=3, n_days=7)
MEDIUM = MarketplaceConfig(n_riders=20_000, n_drivers=2_000, n_cities=3, n_days=14)


def make(lift: float = 0.05, **overrides) -> ExperimentScenario:
    base = dict(
        name="patho_test",
        hypothesis="Treatment changes rider behaviour.",
        primary_metric=Metric.RIDE_REQUESTED,
        effects=[TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=lift)],
        marketplace=SMALL,
    )
    base.update(overrides)
    return ExperimentScenario(**base)


def clean_twin(scenario: ExperimentScenario) -> ExperimentScenario:
    return scenario.model_copy(update={"pathologies": Pathologies()})


def daily_lift(sessions: pd.DataFrame, metric: Metric = Metric.RIDE_REQUESTED) -> pd.Series:
    """Realised relative lift of ``metric`` on each day."""
    means = sessions.groupby(["day", "variant"], observed=True)[metric.value].mean().unstack()
    return means[Variant.TREATMENT] / means[Variant.CONTROL] - 1.0


def mean_lift_over_seeds(scenario: ExperimentScenario, n_reps: int) -> tuple[float, float]:
    """Mean realised ride_requested lift over seeds, and its standard error."""
    lifts = np.array(
        [
            realised_lifts(simulate(scenario.model_copy(update={"seed": s})).sessions)[
                Metric.RIDE_REQUESTED
            ]
            for s in range(n_reps)
        ]
    )
    return float(lifts.mean()), float(lifts.std(ddof=1) / np.sqrt(n_reps))


# --- seasonality ----------------------------------------------------------------------


def test_seasonality_multiplier_shape():
    cfg = SeasonalityConfig(enabled=True, weekly_amplitude=0.3, peak_weekday=5)
    mult = seasonality_multiplier(np.arange(7), cfg)
    assert mult.mean() == pytest.approx(1.0), "averages exactly 1 over a week"
    assert int(np.argmax(mult)) == 5
    assert mult.max() == pytest.approx(1.3)
    assert mult.min() >= 1.0 - 0.3
    np.testing.assert_array_equal(seasonality_multiplier(np.arange(7), SeasonalityConfig()), 1.0)


def test_seasonality_is_detectable_in_session_counts():
    cfg = SeasonalityConfig(enabled=True, weekly_amplitude=0.25, peak_weekday=4)
    s = simulate(make(pathologies=Pathologies(seasonality=cfg))).sessions
    per_weekday = s.groupby("weekday").size().reindex(range(7)).to_numpy()
    assert int(np.argmax(per_weekday)) == 4
    # Uniform-over-weekdays is rejected decisively (SMALL has one session-day per weekday).
    assert stats.chisquare(per_weekday).pvalue < 1e-10
    # Peak-to-trough ratio is close to the configured cycle.
    expected = seasonality_multiplier(np.arange(7), cfg)
    observed = per_weekday / per_weekday.mean()
    np.testing.assert_allclose(observed, expected, atol=0.05)


def test_clean_session_counts_show_no_weekly_cycle():
    s = simulate(make(marketplace=MEDIUM)).sessions
    per_weekday = s.groupby("weekday").size().to_numpy()
    assert per_weekday.max() / per_weekday.min() < 1.05


def test_seasonality_keeps_weekly_volume_and_lift():
    cfg = SeasonalityConfig(enabled=True, weekly_amplitude=0.4)
    scenario = make(marketplace=MEDIUM, pathologies=Pathologies(seasonality=cfg))
    s = simulate(scenario).sessions
    m = MEDIUM
    assert len(s) == pytest.approx(m.n_riders * m.n_days * m.sessions_per_rider_per_day, rel=0.02)
    # Seasonality moves both arms together, so the lift is still the ground truth.
    assert realised_lifts(s)[Metric.RIDE_REQUESTED] == pytest.approx(0.05, abs=0.02)


def test_seasonality_leaves_assignment_unchanged():
    cfg = SeasonalityConfig(enabled=True)
    scenario = make(pathologies=Pathologies(seasonality=cfg), seed=4)
    pd.testing.assert_frame_equal(
        simulate(scenario).assignments, simulate(clean_twin(scenario)).assignments
    )


# --- SRM ------------------------------------------------------------------------------


def test_misassign_bernoulli_hits_actual_share():
    rng = np.random.default_rng(0)
    planned = rng.random(200_000) < 0.5
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.56)
    bugged = misassign(planned, 0.5, cfg, np.random.default_rng(1))
    assert bugged.mean() == pytest.approx(0.56, abs=0.004)
    assert bugged[planned].all(), "units only move from control into treatment"


def test_misassign_can_drain_treatment():
    planned = np.random.default_rng(0).random(200_000) < 0.5
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.45)
    bugged = misassign(planned, 0.5, cfg, np.random.default_rng(1))
    assert bugged.mean() == pytest.approx(0.45, abs=0.004)
    assert not bugged[~planned].any(), "units only move from treatment into control"


def test_misassign_disabled_is_identity_copy():
    planned = np.array([True, False, True])
    out = misassign(planned, 0.5, SRMConfig(), np.random.default_rng(0))
    np.testing.assert_array_equal(out, planned)
    assert out is not planned


@pytest.mark.parametrize(
    "actual, expected_treated",
    [(0.7, 14), (0.52, 11), (0.3, 6), (0.05, 1)],
)
def test_misassign_exact_for_clusters(actual, expected_treated):
    planned = np.zeros(20, dtype=bool)
    planned[:10] = True
    cfg = SRMConfig(enabled=True, actual_treatment_share=actual)
    out = misassign(planned, 0.5, cfg, np.random.default_rng(0), exact=True)
    # round(actual * 20), but at least one cluster moves and both arms stay non-empty.
    assert out.sum() == expected_treated


def test_misassign_exact_raises_when_arm_would_empty():
    planned = np.array([True, False])
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.9)
    with pytest.raises(ValueError, match="non-empty"):
        misassign(planned, 0.5, cfg, np.random.default_rng(0), exact=True)


@pytest.mark.parametrize("unit", [Unit.RIDER, Unit.DRIVER])
def test_srm_is_detectable_by_chi_square(unit):
    """A 55/45 split over 3,000 units is flagged by the standard SRM check; the clean
    twin is not."""
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.55)
    m = SMALL.model_copy(update={"n_drivers": 3_000})
    scenario = make(unit=unit, marketplace=m, pathologies=Pathologies(srm=cfg))
    for sc, should_flag in [(scenario, True), (clean_twin(scenario), False)]:
        variants = simulate(sc).assignments["variant"]
        n_treat = int((variants == Variant.TREATMENT).sum())
        n_ctrl = len(variants) - n_treat
        p = stats.chisquare([n_ctrl, n_treat], [len(variants) / 2] * 2).pvalue
        assert bool(p < 1e-3) == should_flag, (unit, should_flag, p)


def test_srm_moves_only_control_units_into_treatment():
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.6)
    scenario = make(pathologies=Pathologies(srm=cfg), seed=9)
    bugged = simulate(scenario).assignments["variant"] == Variant.TREATMENT
    clean = simulate(clean_twin(scenario)).assignments["variant"] == Variant.TREATMENT
    assert bugged[clean].all()
    assert (bugged & ~clean).sum() > 0


def test_random_srm_leaves_the_lift_unbiased():
    """Units are moved at random, so the estimate is still centred on the truth. The SRM
    is a red flag about the pipeline, not a bias the simulator bakes in."""
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.6)
    mean, se = mean_lift_over_seeds(make(lift=0.05, pathologies=Pathologies(srm=cfg)), 30)
    assert abs(mean - 0.05) < 4 * se + 1e-3


def test_srm_in_city_day_design_changes_cluster_count():
    cfg = SRMConfig(enabled=True, actual_treatment_share=0.7)
    r = simulate(make(unit=Unit.CITY_DAY, pathologies=Pathologies(srm=cfg)))
    n_clusters = SMALL.n_cities * SMALL.n_days
    assert (r.assignments["variant"] == Variant.TREATMENT).sum() == round(0.7 * n_clusters)


def test_example_srm_scenario_fails_the_srm_check():
    scenario = load_scenario(EXAMPLES / "surge_banner_srm.yaml")
    variants = simulate(scenario).assignments["variant"]
    n_treat = int((variants == Variant.TREATMENT).sum())
    assert stats.binomtest(n_treat, len(variants), scenario.treatment_share).pvalue < 1e-6


# --- novelty --------------------------------------------------------------------------


def test_novelty_multiplier_decay():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=4.0, half_life_days=2.0)
    mult = novelty_multiplier(np.arange(30), cfg)
    assert mult[0] == pytest.approx(4.0)
    assert mult[2] == pytest.approx(2.5), "halfway back to 1 after one half-life"
    assert np.all(np.diff(mult) < 0)
    assert mult[-1] == pytest.approx(1.0, abs=1e-3)
    np.testing.assert_array_equal(novelty_multiplier(np.arange(5), NoveltyConfig()), 1.0)


def test_novelty_daily_lift_tracks_decay_curve():
    """Averaged over seeds, the realised lift on each day matches ``L * nov(day)``."""
    cfg = NoveltyConfig(enabled=True, initial_multiplier=4.0, half_life_days=1.5)
    scenario = make(lift=0.05, pathologies=Pathologies(novelty=cfg))
    reps = pd.DataFrame(
        [daily_lift(simulate(scenario.model_copy(update={"seed": s})).sessions) for s in range(30)]
    )
    expected = 0.05 * novelty_multiplier(np.arange(SMALL.n_days), cfg)
    se = reps.std(ddof=1) / np.sqrt(len(reps))
    assert np.all(np.abs(reps.mean().to_numpy() - expected) < 4 * se.to_numpy() + 2e-3)


def test_novelty_is_detectable_as_a_declining_daily_lift():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=4.0, half_life_days=2.0)
    scenario = make(lift=0.05, marketplace=MEDIUM, pathologies=Pathologies(novelty=cfg))
    s = simulate(scenario).sessions
    trend = stats.linregress(np.arange(MEDIUM.n_days), daily_lift(s).to_numpy())
    assert trend.slope < 0 and trend.pvalue < 0.01
    # Pooling the whole window overstates the long-run (true) lift.
    assert realised_lifts(s)[Metric.RIDE_REQUESTED] > 0.05 + 0.02
    # The clean twin shows no trend.
    flat = stats.linregress(
        np.arange(MEDIUM.n_days), daily_lift(simulate(clean_twin(scenario)).sessions).to_numpy()
    )
    assert flat.pvalue > 0.01


def test_novelty_late_days_recover_true_lift():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=3.0, half_life_days=1.0)
    m = MEDIUM.model_copy(update={"n_days": 21})
    s = simulate(make(lift=0.05, marketplace=m, pathologies=Pathologies(novelty=cfg))).sessions
    late = realised_lifts(s[s["day"] >= 10])[Metric.RIDE_REQUESTED]
    assert late == pytest.approx(0.05, abs=0.015)


def test_novelty_does_not_change_ground_truth():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=5.0)
    r = simulate(make(lift=0.03, pathologies=Pathologies(novelty=cfg)))
    assert r.ground_truth[Metric.RIDE_REQUESTED] == pytest.approx(0.03)


# --- spillover ------------------------------------------------------------------------


def test_treated_share_by_cell():
    cell = np.array([0, 0, 0, 1, 1, 3])
    treated = np.array([True, False, False, True, True, False])
    np.testing.assert_allclose(
        treated_share_by_cell(cell, treated, n_cells=4), [1 / 3] * 3 + [1.0, 1.0, 0.0]
    )


def test_spillover_factor():
    cfg = SpilloverConfig(enabled=True, control_contamination=0.5)
    treated = np.array([True, False, False])
    exposure = np.array([0.5, 0.5, 0.0])
    np.testing.assert_allclose(spillover_factor(0.1, exposure, treated, cfg), [1.0, 0.975, 1.0])
    np.testing.assert_array_equal(spillover_factor(0.1, exposure, treated, SpilloverConfig()), 1.0)


def test_spillover_lowers_control_and_leaves_treatment_untouched():
    """Paired with its clean twin, only control outcomes move."""
    cfg = SpilloverConfig(enabled=True, control_contamination=0.6)
    scenario = make(lift=0.08, marketplace=MEDIUM, pathologies=Pathologies(spillover=cfg))
    spill, clean = simulate(scenario).sessions, simulate(clean_twin(scenario)).sessions
    is_treated = clean["variant"] == Variant.TREATMENT
    # Same random draws, same treated probabilities -> identical treated requests.
    assert spill.loc[is_treated, "ride_requested"].equals(clean.loc[is_treated, "ride_requested"])
    drop = (
        spill.loc[~is_treated, "ride_requested"].mean()
        / clean.loc[~is_treated, "ride_requested"].mean()
        - 1.0
    )
    assert drop == pytest.approx(-0.6 * 0.5 * 0.08, abs=0.006)


def test_spillover_inflates_rider_level_estimate():
    """A rider-randomized test overstates the true (global) lift.

    With contamination ``c`` and about half of each city-day treated, the naive estimate
    converges to ``(1 + L) / (1 - c L / 2) - 1`` rather than ``L``.
    """
    lift, c = 0.08, 0.8
    cfg = SpilloverConfig(enabled=True, control_contamination=c)
    scenario = make(lift=lift, marketplace=MEDIUM, pathologies=Pathologies(spillover=cfg))
    mean, se = mean_lift_over_seeds(scenario, 15)
    expected = (1 + lift) / (1 - c * lift / 2) - 1
    assert abs(mean - expected) < 4 * se + 1e-3
    assert mean - lift > 4 * se, "bias is detectable against the ground truth"


def test_city_day_randomization_removes_spillover():
    """Under a switchback design, control city-days have no treated sessions to share
    supply with, so the data is identical to the clean twin."""
    cfg = SpilloverConfig(enabled=True, control_contamination=0.8)
    scenario = make(lift=0.05, unit=Unit.CITY_DAY, pathologies=Pathologies(spillover=cfg))
    pd.testing.assert_frame_equal(
        simulate(scenario).sessions, simulate(clean_twin(scenario)).sessions
    )


def test_spillover_estimate_differs_between_designs():
    """The footprint an analyst can check: rider- and city-day-level estimates disagree."""
    cfg = SpilloverConfig(enabled=True, control_contamination=0.8)
    patho = Pathologies(spillover=cfg)
    rider, se_r = mean_lift_over_seeds(make(lift=0.08, marketplace=MEDIUM, pathologies=patho), 15)
    switchback, se_s = mean_lift_over_seeds(
        make(lift=0.08, unit=Unit.CITY_DAY, marketplace=MEDIUM, pathologies=patho), 15
    )
    assert rider - switchback > 3 * np.hypot(se_r, se_s)
    assert abs(switchback - 0.08) < 4 * se_s + 1e-3


# --- feasibility with pathologies -----------------------------------------------------


def test_novelty_can_make_request_probability_infeasible():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=10.0)
    with pytest.raises(ValueError, match="request probability"):
        simulate(make(lift=0.2, pathologies=Pathologies(novelty=cfg)))


def test_novelty_can_make_a_factor_non_positive():
    cfg = NoveltyConfig(enabled=True, initial_multiplier=3.0)
    effects = [TreatmentEffect(metric=Metric.FARE, relative_lift=-0.5)]
    with pytest.raises(ValueError, match="non-positive"):
        simulate(make(effects=effects, pathologies=Pathologies(novelty=cfg)))


def test_spillover_of_a_negative_lift_is_checked():
    """A negative lift raises control outcomes, which can also push P(request) above 1."""
    m = SMALL.model_copy(update={"base_request_rate": 0.5})
    cfg = SpilloverConfig(enabled=True, control_contamination=1.0)
    with pytest.raises(ValueError, match="request probability"):
        simulate(make(lift=-0.3, marketplace=m, pathologies=Pathologies(spillover=cfg)))


# --- examples -------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.stem)
def test_examples_simulate_without_warnings(path):
    scenario = load_scenario(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate(scenario)
    assert len(result.sessions) > 0


def test_example_novelty_scenario_shows_decay():
    scenario = load_scenario(EXAMPLES / "home_screen_redesign_novelty.yaml")
    assert scenario.pathologies.active == ["novelty"]
    lifts = daily_lift(simulate(scenario).sessions, scenario.primary_metric)
    assert lifts.iloc[:2].mean() > lifts.iloc[-7:].mean()


def test_example_spillover_scenario_uses_rider_randomization():
    scenario = load_scenario(EXAMPLES / "rider_discount_spillover.yaml")
    assert "spillover" in scenario.pathologies.active
    assert scenario.unit is Unit.RIDER
