"""Tests for the YAML metric catalog."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from expagent.simulator import Metric, load_scenario
from expagent.warehouse import MetricCatalog, MetricDefinition, default_catalog, load_catalog
from expagent.warehouse.schema import METRIC_COLUMNS

EXAMPLES = Path(__file__).parents[1] / "scenarios" / "examples"


def definition(**overrides) -> MetricDefinition:
    base = dict(
        name="rides",
        label="Rides per session",
        description="Completed rides per session.",
        numerator="ride_completed",
        owner="marketplace",
    )
    base.update(overrides)
    return MetricDefinition(**base)


class TestDefaultCatalog:
    def test_loads_and_is_frozen(self):
        catalog = default_catalog()
        assert catalog.version == 1
        assert len(catalog) == 6
        with pytest.raises(ValidationError):
            catalog.metrics[0].name = "other"

    def test_every_simulator_metric_has_a_catalog_entry(self):
        catalog = default_catalog()
        for metric in Metric:
            assert metric.value in catalog

    def test_simulator_metrics_are_defined_as_the_simulator_measures_them(self):
        """Fare and wait time are per completed ride; requests and rides are per session."""
        catalog = default_catalog()
        assert catalog.get("ride_requested").counts_sessions
        assert catalog.get("ride_completed").counts_sessions
        assert catalog.get("fare").denominator == "ride_completed"
        assert catalog.get("wait_time").denominator == "ride_completed"

    def test_every_example_scenario_metric_is_in_the_catalog(self):
        catalog = default_catalog()
        for path in EXAMPLES.glob("*.yaml"):
            scenario = load_scenario(path)
            for metric in (scenario.primary_metric, *scenario.guardrail_metrics):
                assert metric.value in catalog, f"{path.name}: {metric}"

    def test_guardrails(self):
        catalog = default_catalog()
        names = [m.name for m in catalog.guardrails]
        assert names == ["completion_rate", "wait_time"]
        assert catalog.get("wait_time").higher_is_better is False

    def test_columns_are_session_columns(self):
        for m in default_catalog().metrics:
            assert m.numerator in METRIC_COLUMNS
            assert m.counts_sessions or m.denominator in METRIC_COLUMNS

    def test_lookup_suggests_close_names(self):
        catalog = default_catalog()
        with pytest.raises(KeyError, match="did you mean wait_time"):
            catalog.get("wait_tme")
        with pytest.raises(KeyError, match="no metric 'xyz'"):
            catalog.get("xyz")

    def test_by_owner(self):
        names = [m.name for m in default_catalog().by_owner("supply-ops")]
        assert names == ["completion_rate", "wait_time"]

    def test_describe(self):
        text = default_catalog().describe()
        assert len(text.splitlines()) == 6
        assert (
            "wait_time: Wait time per completed ride = SUM(wait_time) per ride_completed; "
            "lower is better; guardrail (max 2% degradation). Owner: supply-ops." in text
        )
        assert "ride_requested: Ride requests per session = SUM(ride_requested) per session" in (
            text
        )


class TestGuardrailDegradation:
    def test_lower_is_better(self):
        wait = default_catalog().get("wait_time")  # tolerates +2%
        assert not wait.is_degraded(0.019)
        assert wait.is_degraded(0.021)
        assert not wait.is_degraded(-0.30)  # faster pickups are good

    def test_higher_is_better(self):
        completion = default_catalog().get("completion_rate")  # tolerates -1%
        assert not completion.is_degraded(-0.009)
        assert completion.is_degraded(-0.011)
        assert not completion.is_degraded(0.05)

    def test_only_for_guardrails(self):
        with pytest.raises(ValueError, match="not a guardrail"):
            default_catalog().get("fare").is_degraded(0.1)


class TestValidation:
    def test_valid_definition(self):
        m = definition()
        assert m.denominator == "sessions"
        assert m.counts_sessions

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"numerator": "fare; DROP TABLE sessions"}, "numerator must be one of"),
            ({"numerator": "sessions"}, "numerator must be one of"),
            ({"denominator": "riders"}, "denominator must be one of"),
            ({"numerator": "fare", "denominator": "fare"}, "are the same"),
            ({"guardrail": True}, "needs a max_relative_degradation"),
            ({"max_relative_degradation": 0.01}, "isn't a guardrail"),
            ({"guardrail": True, "max_relative_degradation": 0.0}, "greater than 0"),
            ({"name": "Rides"}, "pattern"),
            ({"name": "rides per session"}, "pattern"),
            ({"owner": ""}, "at least 1"),
            ({"colour": "blue"}, "Extra inputs"),
        ],
    )
    def test_invalid_definitions(self, overrides, match):
        with pytest.raises(ValidationError, match=match):
            definition(**overrides)

    def test_duplicate_names(self):
        with pytest.raises(ValidationError, match="duplicate metric names"):
            MetricCatalog(metrics=(definition(), definition()))

    def test_empty_catalog(self):
        with pytest.raises(ValidationError):
            MetricCatalog(metrics=())


class TestLoadCatalog:
    def test_round_trip_through_yaml(self, tmp_path):
        catalog = default_catalog()
        path = tmp_path / "catalog.yaml"
        path.write_text(yaml.safe_dump(catalog.model_dump(mode="json")), encoding="utf-8")
        assert load_catalog(path) == catalog

    def test_rejects_non_mapping(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected a YAML mapping"):
            load_catalog(path)

    def test_reports_the_bad_metric(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text(
            "metrics:\n"
            "  - {name: x, label: X, description: d, numerator: nope, owner: me}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValidationError, match="numerator must be one of"):
            load_catalog(path)
