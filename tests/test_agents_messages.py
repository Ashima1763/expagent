"""Tests for the typed conversation messages and the inter-agent hand-off envelope."""

import pytest
from pydantic import BaseModel, ValidationError

from expagent.agents import (
    AgentName,
    Handoff,
    LLMRequest,
    LLMResponse,
    Message,
    Question,
    Role,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
    check_tool_pairing,
)

SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}


def call(id_: str = "c1", name: str = "run_sql") -> ToolCall:
    return ToolCall(id=id_, name=name, arguments={"sql": "SELECT 1"})


class TestMessage:
    def test_constructors(self):
        assert Message.user("hi").role is Role.USER
        m = Message.assistant("ok", [call()])
        assert m.role is Role.ASSISTANT and m.tool_calls[0].name == "run_sql"
        t = Message.tool_result("c1", "boom", is_error=True)
        assert t.role is Role.TOOL and t.tool_call_id == "c1" and t.is_error

    def test_frozen(self):
        m = Message.user("hi")
        with pytest.raises(ValidationError):
            m.content = "changed"

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(role="user", content="x", tool_calls=(call(),)), "only assistant"),
            (dict(role="tool", content="x"), "tool_call_id is required"),
            (dict(role="user", content="x", tool_call_id="c1"), "tool_call_id is required"),
            (dict(role="assistant", content="x", is_error=True), "is_error only"),
            (dict(role="user", content="   "), "non-empty content"),
            (dict(role="assistant", content=""), "content or tool calls"),
            (
                dict(role="assistant", tool_calls=(call("a"), call("a"))),
                "duplicate tool call ids",
            ),
        ],
    )
    def test_rejects_invalid_shapes(self, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            Message(**kwargs)

    def test_assistant_with_only_tool_calls_is_valid(self):
        assert Message.assistant(tool_calls=[call()]).content == ""

    def test_tool_call_needs_id_and_name(self):
        with pytest.raises(ValidationError):
            ToolCall(id="", name="x")
        with pytest.raises(ValidationError):
            ToolCall(id="a", name="")


class TestToolPairing:
    def test_valid_conversation(self):
        check_tool_pairing(
            [
                Message.user("q"),
                Message.assistant(tool_calls=[call("a"), call("b")]),
                Message.tool_result("b", "2"),
                Message.tool_result("a", "1"),
                Message.assistant("done"),
                Message.user("again"),
            ]
        )

    @pytest.mark.parametrize(
        "messages, match",
        [
            (
                [Message.user("q"), Message.assistant(tool_calls=[call("a")])],
                "at the end were never answered",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(tool_calls=[call("a"), call("b")]),
                    Message.tool_result("a", "1"),
                    Message.assistant("done"),
                ],
                r"\['b'\] were never answered",
            ),
            (
                [Message.user("q"), Message.tool_result("a", "1")],
                "doesn't answer",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(tool_calls=[call("a")]),
                    Message.tool_result("a", "1"),
                    Message.tool_result("a", "1"),
                ],
                "answers it twice",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(tool_calls=[call("a")]),
                    Message.user("interrupt"),
                    Message.tool_result("a", "1"),
                ],
                "never answered",
            ),
        ],
    )
    def test_violations(self, messages, match):
        with pytest.raises(ValueError, match=match):
            check_tool_pairing(messages)


class TestRequest:
    def test_valid_request(self):
        spec = ToolSpec(name="run_sql", description="Run SQL.", parameters=SCHEMA)
        req = LLMRequest(system="You are an analyst.", messages=(Message.user("q"),), tools=(spec,))
        assert req.max_tokens == 1024 and req.temperature == 0.0

    def test_must_start_with_user(self):
        with pytest.raises(ValidationError, match="start with a user message"):
            LLMRequest(messages=(Message.assistant("hi"),))

    def test_needs_a_message(self):
        with pytest.raises(ValidationError):
            LLMRequest(messages=())

    def test_rejects_unanswered_tool_calls(self):
        with pytest.raises(ValidationError, match="never answered"):
            LLMRequest(messages=(Message.user("q"), Message.assistant(tool_calls=[call()])))

    def test_rejects_duplicate_tools(self):
        spec = ToolSpec(name="t", description="d", parameters={"type": "object"})
        with pytest.raises(ValidationError, match="duplicate tool names"):
            LLMRequest(messages=(Message.user("q"),), tools=(spec, spec))

    @pytest.mark.parametrize("kwargs", [dict(max_tokens=0), dict(temperature=1.5)])
    def test_limits(self, kwargs):
        with pytest.raises(ValidationError):
            LLMRequest(messages=(Message.user("q"),), **kwargs)


class TestToolSpec:
    @pytest.mark.parametrize("name", ["", "has space", "a" * 65, "dot.name"])
    def test_rejects_bad_names(self, name):
        with pytest.raises(ValidationError):
            ToolSpec(name=name, description="d", parameters={"type": "object"})

    def test_requires_object_schema(self):
        with pytest.raises(ValidationError, match="object schema"):
            ToolSpec(name="t", description="d", parameters={"type": "string"})


class TestResponseAndUsage:
    def test_tool_use_needs_calls(self):
        with pytest.raises(ValidationError, match="no tool calls"):
            LLMResponse(stop_reason=StopReason.TOOL_USE)

    def test_to_message(self):
        r = LLMResponse(content="x", tool_calls=(call(),), stop_reason=StopReason.TOOL_USE)
        m = r.to_message()
        assert m.role is Role.ASSISTANT and m.tool_calls == r.tool_calls

    def test_usage_adds(self):
        total = Usage(input_tokens=3, output_tokens=4) + Usage(input_tokens=10, output_tokens=1)
        assert (total.input_tokens, total.output_tokens, total.total_tokens) == (13, 5, 18)
        with pytest.raises(ValidationError):
            Usage(input_tokens=-1)


class Note(BaseModel):
    text: str


class TestHandoff:
    def test_typed_payload_round_trip(self):
        h = Handoff[Question](
            sender=AgentName.USER,
            recipient=AgentName.PLANNER,
            payload=Question(text="Did the referral reward lift rides?", experiment_id="exp-1"),
        )
        again = Handoff[Question].model_validate_json(h.model_dump_json())
        assert again == h and isinstance(again.payload, Question)

    def test_payload_is_validated_against_its_type(self):
        with pytest.raises(ValidationError):
            Handoff[Question](
                sender="user", recipient="planner", payload={"text": "", "extra": 1}
            )
        with pytest.raises(ValidationError):
            Handoff[Question](sender="user", recipient="planner", payload=Note(text="x"))

    def test_no_self_handoff_or_unknown_agent(self):
        q = Question(text="q")
        with pytest.raises(ValidationError, match="itself"):
            Handoff[Question](sender="critic", recipient="critic", payload=q)
        with pytest.raises(ValidationError):
            Handoff[Question](sender="ceo", recipient="planner", payload=q)
