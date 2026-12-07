"""Tests for the tool registry: specs, validation, error reporting and output rendering."""

import json

import pandas as pd
import pytest
from pydantic import BaseModel, ConfigDict, Field

from expagent.agents import Tool, ToolCall, ToolOutcome, ToolRegistry, render_output
from expagent.agents.messages import Role
from expagent.stats import srm_check


class AddArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: float = Field(description="First number.")
    b: float = Field(default=0.0, description="Second number.")


class Point(BaseModel):
    x: int
    y: int


def add(args: AddArgs) -> float:
    """Add two numbers.

    Use it for sums.
    """
    return args.a + args.b


def divide(args: AddArgs) -> float:
    return args.a / args.b


def call(name: str = "add", **arguments) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.tool()(add)
    reg.register(Tool("divide", "Divide a by b.", AddArgs, divide))
    return reg


class TestRegistration:
    def test_decorator_infers_name_model_and_description(self, registry):
        tool = registry.get("add")
        assert tool.input_model is AddArgs
        assert tool.description == "Add two numbers.\n\nUse it for sums."
        assert registry.names == ["add", "divide"] and len(registry) == 2 and "add" in registry

    def test_spec_is_the_argument_model_schema(self, registry):
        spec = registry.get("add").spec()
        assert spec.parameters == AddArgs.model_json_schema()
        assert spec.parameters["required"] == ["a"]
        assert spec.parameters["additionalProperties"] is False
        assert [s.name for s in registry.specs(["divide"])] == ["divide"]

    def test_duplicate_names_rejected(self, registry):
        with pytest.raises(ValueError, match="already registered"):
            registry.register(Tool("add", "again", AddArgs, add))

    @pytest.mark.parametrize("name", ["bad name", "", "x" * 65])
    def test_invalid_names(self, name):
        with pytest.raises(ValueError, match="invalid tool name"):
            Tool(name, "d", AddArgs, add)

    def test_needs_description_and_model(self):
        with pytest.raises(ValueError, match="description"):
            Tool("t", "  ", AddArgs, add)
        with pytest.raises(TypeError, match="pydantic model"):
            Tool("t", "d", dict, add)  # type: ignore[arg-type]

    def test_decorator_checks_the_signature(self):
        reg = ToolRegistry()
        with pytest.raises(TypeError, match="exactly one parameter"):
            reg.tool()(lambda a, b: a)
        with pytest.raises(TypeError, match="annotate"):

            def untyped(args):
                return args

            reg.tool()(untyped)

    def test_get_unknown_suggests(self, registry):
        with pytest.raises(KeyError, match="did you mean 'add'"):
            registry.get("ad")

    def test_subset(self, registry):
        sub = registry.subset(["divide"])
        assert sub.names == ["divide"] and sub.max_output_chars == registry.max_output_chars
        assert registry.names == ["add", "divide"]


class TestExecute:
    def test_success_keeps_the_raw_value(self, registry):
        out = registry.execute(call(a=2, b=3.5))
        assert not out.is_error and out.output == "5.5" and out.value == 5.5
        msg = out.to_message()
        assert msg.role is Role.TOOL and msg.tool_call_id == "c1" and not msg.is_error

    def test_unknown_tool(self, registry):
        out = registry.execute(call("ad", a=1))
        assert out.is_error and out.error_type == "unknown_tool"
        assert "did you mean 'add'" in out.output and "Available tools: add, divide" in out.output

    @pytest.mark.parametrize(
        "arguments, expected",
        [
            ({}, "a: Field required"),
            ({"a": "two"}, "a: Input should be a valid number"),
            ({"a": 1, "c": 2}, "c: Extra inputs are not permitted"),
        ],
    )
    def test_invalid_arguments_are_reported_not_raised(self, registry, arguments, expected):
        out = registry.execute(ToolCall(id="c1", name="add", arguments=arguments))
        assert out.is_error and out.error_type == "invalid_arguments"
        assert expected in out.output and out.value is None

    def test_adapter_parse_errors_are_reported(self, registry):
        bad = ToolCall(id="c1", name="add", parse_error="invalid JSON")
        out = registry.execute(bad)
        assert out.is_error and "not a JSON object: invalid JSON" in out.output

    def test_exceptions_in_the_tool_are_reported(self, registry):
        out = registry.execute(call("divide", a=1, b=0))
        assert out.is_error and out.error_type == "ZeroDivisionError"
        assert out.output.startswith("divide failed with ZeroDivisionError")
        assert out.to_message().is_error

    def test_execute_all_keeps_order(self, registry):
        outs = registry.execute_all([call(a=1), call("divide", a=1, b=0), call(a=2)])
        assert [o.is_error for o in outs] == [False, True, False]

    def test_long_output_is_truncated(self):
        reg = ToolRegistry(max_output_chars=50)
        reg.register(Tool("long", "Long output.", AddArgs, lambda args: "x" * 500))
        out = reg.execute(call("long", a=1))
        assert out.truncated and out.output.startswith("x" * 50)
        assert "500 characters, first 50 shown" in out.output
        assert out.value == "x" * 500  # the raw value is never cut

    def test_outcome_serialisation_excludes_raw_value(self, registry):
        out = registry.execute(call(a=1))
        assert "value" not in out.model_dump()
        assert isinstance(out, ToolOutcome)

    def test_rejects_bad_limit(self):
        with pytest.raises(ValueError):
            ToolRegistry(max_output_chars=0)


class _HasText:
    def to_text(self) -> str:
        return "custom text"


class TestRenderOutput:
    def test_string(self):
        assert render_output("plain") == "plain"

    def test_to_text_wins(self):
        assert render_output(_HasText()) == "custom text"

    def test_pydantic_model_as_json(self):
        assert json.loads(render_output(Point(x=1, y=2))) == {"x": 1, "y": 2}

    def test_summary_line_comes_first(self):
        result = srm_check(5_000, 5_600)
        first, body = render_output(result).split("\n", 1)
        assert first == result.summary() and first.startswith("SRM DETECTED")
        assert json.loads(body)["p_value"] == result.p_value

    def test_dataframe_as_csv(self):
        frame = pd.DataFrame({"variant": ["control", "treatment"], "n": [10, 12]})
        assert render_output(frame) == "variant,n\ncontrol,10\ntreatment,12\n"

    def test_fallback_json(self):
        assert json.loads(render_output({"a": [1, 2]})) == {"a": [1, 2]}
        assert render_output({"when": pd.Timestamp("2026-01-01")}).startswith('{"when": "2026')
