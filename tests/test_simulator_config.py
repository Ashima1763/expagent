from pathlib import Path

import pytest
from pydantic import ValidationError

from expagent.simulator import (
    Decision,
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    Pathologies,
    SRMConfig,
    TreatmentEffect,
    Unit,
    load_scenario,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios" / "examples"


def make(**overrides) -> ExperimentScenario:
    base = dict(
        name="test_scenario",
        hypothesis="Treatment increases requests.",
        primary_metric=Metric.RIDE_REQUESTED,
    )
    base.update(overrides)
    return ExperimentScenario(**base)


def test_defaults_are_valid():
    s = make()
    assert s.unit is Unit.RIDER
    assert s.treatment_share == 0.5
    assert s.marketplace == MarketplaceConfig()
    assert s.pathologies.active == []


def test_true_lift_returns_configured_effect_or_zero():
    s = make(effects=[TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.04)])
    assert s.true_lift(Metric.RIDE_REQUESTED) == pytest.approx(0.04)
    assert s.true_lift(Metric.FARE) == 0.0


@pytest.mark.parametrize("share", [0.0, 1.0, -0.1, 1.5])
def test_treatment_share_must_be_strictly_between_0_and_1(share):
    with pytest.raises(ValidationError):
        make(treatment_share=share)


def test_duplicate_effect_metrics_rejected():
    with pytest.raises(ValidationError, match="at most one"):
        make(
            effects=[
                TreatmentEffect(metric=Metric.FARE, relative_lift=0.01),
                TreatmentEffect(metric=Metric.FARE, relative_lift=0.02),
            ]
        )


def test_primary_metric_cannot_be_guardrail():
    with pytest.raises(ValidationError, match="guardrail"):
        make(guardrail_metrics=[Metric.RIDE_REQUESTED])


def test_srm_must_differ_from_planned_share():
    with pytest.raises(ValidationError, match="SRM"):
        make(pathologies=Pathologies(srm=SRMConfig(enabled=True, actual_treatment_share=0.5)))


def test_active_pathologies_listed():
    s = make(pathologies=Pathologies(srm=SRMConfig(enabled=True, actual_treatment_share=0.55)))
    assert s.pathologies.active == ["srm"]


def test_lift_bounds_enforced():
    with pytest.raises(ValidationError):
        TreatmentEffect(metric=Metric.FARE, relative_lift=-0.95)


def test_name_must_be_slug():
    with pytest.raises(ValidationError):
        make(name="Not A Slug")


def test_unknown_fields_forbidden():
    with pytest.raises(ValidationError):
        make(unexpected_field=1)


def test_configs_are_immutable():
    s = make()
    with pytest.raises(ValidationError):
        s.seed = 5


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.stem)
def test_example_scenarios_load(path):
    s = load_scenario(path)
    assert s.name == path.stem
    assert s.expected_decision in set(Decision)


def test_srm_example_has_srm_active():
    s = load_scenario(EXAMPLES / "surge_banner_srm.yaml")
    assert "srm" in s.pathologies.active
    assert s.expected_decision is Decision.ITERATE


def test_load_scenario_rejects_non_mapping(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_scenario(bad)
