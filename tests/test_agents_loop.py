"""Tests for the tool-use loop and the trace it records."""

import json

import pytest
from pydantic import BaseModel, ConfigDict

from expagent.agents import (
    EventKind,
    LLMError,
    LLMResponse,
    LoopStop,
    Message,
    Role,
    ScriptedLLM,
    StopReason,
    Tool,
    ToolCall,
    ToolRegistry,
    Trace,
    last_tool_results,
    run_tool_loop,
    tool_use,
)


class SquareArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([Tool("square", "Square a number.", SquareArgs, lambda a: a.x**2)])


def test_plain_reply_ends_in_one_step():
    result = run_tool_loop(ScriptedLLM(["The answer is 4."]), "What is 2 + 2?")
    assert result.completed and result.stop is LoopStop.END_TURN
    assert result.final_text == "The answer is 4." and result.steps == 1
    assert [m.role for m in result.messages] == [Role.USER, Role.ASSISTANT]
    assert result.outcomes == ()


def test_tool_results_are_fed_back(registry):
    llm = ScriptedLLM(
        [
            tool_use(("square", {"x": 3}), ("square", {"x": 4}), text="Let me compute."),
            lambda req: f"Sum of squares: {sum(float(r) for r in last_tool_results(req)):g}",
        ]
    )
    result = run_tool_loop(llm, "Sum of squares of 3 and 4?", registry=registry, system="sys")
    assert result.final_text == "Sum of squares: 25" and result.completed
    assert [o.value for o in result.outcomes] == [9.0, 16.0]
    assert [m.role for m in result.messages] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.TOOL,
        Role.ASSISTANT,
    ]
    # The second request carried the tools, the system prompt and both results.
    second = llm.requests[1]
    assert second.system == "sys" and [t.name for t in second.tools] == ["square"]
    assert [m.content for m in second.messages[-2:]] == ["9.0", "16.0"]
    llm.assert_exhausted()


def test_tool_errors_go_back_to_the_model(registry):
    llm = ScriptedLLM(
        [
            tool_use(("square", {"y": 3})),
            lambda req: "fixed" if req.messages[-1].is_error else "unexpected",
        ]
    )
    result = run_tool_loop(llm, "q", registry=registry)
    assert result.final_text == "fixed"
    assert len(result.errors) == 1 and result.errors[0].error_type == "invalid_arguments"


def test_max_steps_stops_a_model_that_never_finishes(registry):
    llm = ScriptedLLM([tool_use(("square", {"x": i})) for i in range(10)])
    result = run_tool_loop(llm, "q", registry=registry, max_steps=3)
    assert result.stop is LoopStop.MAX_STEPS and not result.completed
    assert result.steps == 3 and len(result.outcomes) == 3 and llm.remaining == 7
    # The conversation is still well formed: every call was answered.
    assert result.messages[-1].role is Role.TOOL


def test_max_tokens_stops_without_running_truncated_calls(registry):
    truncated = LLMResponse(
        content="partial",
        tool_calls=(ToolCall(id="t1", name="square", arguments={"x": 1}),),
        stop_reason=StopReason.MAX_TOKENS,
    )
    result = run_tool_loop(ScriptedLLM([truncated]), "q", registry=registry)
    assert result.stop is LoopStop.MAX_TOKENS and result.outcomes == ()
    assert result.messages[-1].role is Role.USER  # nothing unanswerable appended

    cut_text = LLMResponse(content="half a sente", stop_reason=StopReason.MAX_TOKENS)
    result = run_tool_loop(ScriptedLLM([cut_text]), "q")
    assert result.stop is LoopStop.MAX_TOKENS and result.messages[-1].content == "half a sente"


def test_refusal_and_empty_reply():
    refusal = LLMResponse(content="I can't help with that.", stop_reason=StopReason.REFUSAL)
    assert run_tool_loop(ScriptedLLM([refusal]), "q").stop is LoopStop.REFUSAL
    empty = run_tool_loop(ScriptedLLM([LLMResponse()]), "q")
    assert empty.completed and empty.final_text == "" and len(empty.messages) == 1


def test_no_registry_reports_unknown_tool():
    llm = ScriptedLLM([tool_use(("square", {"x": 1})), "ok"], check_tools=False)
    result = run_tool_loop(llm, "q")
    assert result.errors[0].error_type == "unknown_tool"
    assert llm.requests[0].tools == ()


def test_continues_an_existing_conversation(registry):
    history = [Message.user("first"), Message.assistant("noted"), Message.user("second")]
    llm = ScriptedLLM(["done"])
    result = run_tool_loop(llm, history, registry=registry)
    assert [m.content for m in result.messages] == ["first", "noted", "second", "done"]


def test_usage_sums_over_steps(registry):
    llm = ScriptedLLM([tool_use(("square", {"x": 2})), "four"])
    result = run_tool_loop(llm, "q", registry=registry)
    assert result.usage.input_tokens == sum(r.usage.input_tokens for r in result.responses)
    assert result.usage.total_tokens > 0


def test_bad_client_and_bad_limit():
    class Broken:
        def complete(self, request):
            return "not a response"

    with pytest.raises(LLMError, match="returned str"):
        run_tool_loop(Broken(), "q")
    with pytest.raises(ValueError):
        run_tool_loop(ScriptedLLM([]), "q", max_steps=0)


class TestTrace:
    def test_loop_records_every_call_and_tool(self, registry, tmp_path):
        trace = Trace()
        llm = ScriptedLLM([tool_use(("square", {"x": 3}), ("nope", {})), "done"], check_tools=False)
        run_tool_loop(llm, "q", registry=registry, trace=trace, agent="analyst")

        kinds = [e.kind for e in trace]
        assert kinds == [
            EventKind.LLM_CALL,
            EventKind.TOOL_CALL,
            EventKind.TOOL_CALL,
            EventKind.LLM_CALL,
        ]
        assert [e.index for e in trace] == [0, 1, 2, 3]
        tool_events = trace.filter(kind="tool_call")
        assert tool_events[0].data["arguments"] == {"x": 3}
        assert tool_events[0].summary == "square -> ok"
        assert tool_events[1].summary == "nope -> error (unknown_tool)"
        assert trace.events[0].summary == "scripted -> tool_use (square, nope)"
        assert trace.usage("analyst") == trace.usage() and trace.usage().total_tokens > 0
        assert trace.filter(agent="critic") == []

        path = tmp_path / "trace.jsonl"
        text = trace.to_jsonl(path)
        assert path.read_text() == text
        records = [json.loads(line) for line in text.splitlines()]
        assert len(records) == 4 and records[1]["data"]["output"] == "9.0"

    def test_record_rejects_unserialisable_data(self):
        trace = Trace()
        with pytest.raises(TypeError):
            trace.record("planner", "note", "x", obj=object())
        assert len(trace) == 0
        trace.record("planner", EventKind.HANDOFF, "planner -> data", spec={"mde": 0.02})
        assert trace.to_records()[0]["kind"] == "handoff"
