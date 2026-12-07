"""Tests for ScriptedLLM, the deterministic test double for every agent test."""

import pytest

from expagent.agents import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    ScriptedLLM,
    ScriptExhaustedError,
    StopReason,
    ToolSpec,
    estimate_tokens,
    last_tool_results,
    reply,
    tool_use,
)

SPEC = ToolSpec(name="run_sql", description="Run SQL.", parameters={"type": "object"})


def request(*messages: Message, tools=(SPEC,)) -> LLMRequest:
    return LLMRequest(messages=messages or (Message.user("q"),), tools=tools)


def test_is_an_llm_client():
    assert isinstance(ScriptedLLM([]), LLMClient)


def test_plays_steps_in_order_and_records_requests():
    llm = ScriptedLLM(["first", reply("second")])
    r1 = llm.complete(request())
    r2 = llm.complete(request(Message.user("again")))
    assert (r1.content, r2.content) == ("first", "second")
    assert r1.stop_reason is StopReason.END_TURN and r1.model == "scripted"
    assert [r.messages[-1].content for r in llm.requests] == ["q", "again"]
    assert llm.exhausted and llm.remaining == 0 and llm.calls == 2
    llm.assert_exhausted()


def test_exhausted_script_raises_with_context():
    llm = ScriptedLLM(["only"])
    llm.complete(request())
    with pytest.raises(ScriptExhaustedError, match="exhausted after 1 step.*'more'"):
        llm.complete(request(Message.user("more")))


def test_assert_exhausted_catches_unused_steps():
    llm = ScriptedLLM(["a", "b"])
    llm.complete(request())
    with pytest.raises(AssertionError, match="1 call"):
        llm.assert_exhausted()


def test_callable_steps_see_the_request():
    llm = ScriptedLLM([lambda req: f"you said {req.messages[-1].content}"])
    assert llm.complete(request(Message.user("hello"))).content == "you said hello"


def test_callable_returning_wrong_type():
    llm = ScriptedLLM([lambda req: 42])
    with pytest.raises(LLMError, match="returned int"):
        llm.complete(request())


def test_tool_use_ids_are_unique_across_the_conversation():
    llm = ScriptedLLM(
        [
            tool_use(("run_sql", {"sql": "SELECT 1"}), ("run_sql", {"sql": "SELECT 2"})),
            tool_use(("run_sql", {"sql": "SELECT 3"})),
        ]
    )
    first = llm.complete(request())
    second = llm.complete(request())
    ids = [c.id for c in first.tool_calls + second.tool_calls]
    assert ids == ["toolu_0001", "toolu_0002", "toolu_0003"]
    assert first.stop_reason is StopReason.TOOL_USE
    assert first.tool_calls[1].arguments == {"sql": "SELECT 2"}


def test_ids_can_be_kept():
    llm = ScriptedLLM([tool_use(("run_sql", {}))], renumber_tool_ids=False)
    assert llm.complete(request()).tool_calls[0].id == "call_0"


def test_rejects_tools_the_request_did_not_offer():
    llm = ScriptedLLM([tool_use(("drop_table", {}))])
    with pytest.raises(LLMError, match="drop_table.*didn't offer"):
        llm.complete(request())
    lenient = ScriptedLLM([tool_use(("drop_table", {}))], check_tools=False)
    assert lenient.complete(request()).tool_calls[0].name == "drop_table"


def test_tool_use_needs_a_call():
    with pytest.raises(ValueError):
        tool_use()


def test_usage_is_a_deterministic_estimate():
    llm = ScriptedLLM(["x" * 40, "x" * 40])
    a = llm.complete(request(Message.user("y" * 400)))
    b = llm.complete(request(Message.user("y" * 400)))
    assert a.usage == b.usage
    assert a.usage.output_tokens == 10
    assert a.usage.input_tokens >= 100  # 400 characters of prompt plus the tool spec
    assert estimate_tokens("") == 0 and estimate_tokens("abcde") == 2


def test_last_tool_results():
    req = LLMRequest(
        messages=(
            Message.user("q"),
            Message.assistant(tool_calls=tool_use(("a", {}), ("b", {})).tool_calls),
            Message.tool_result("call_0", "one"),
            Message.tool_result("call_1", "two"),
        )
    )
    assert last_tool_results(req) == ["one", "two"]
    assert last_tool_results(request()) == []


def test_fixed_response_passes_through_unchanged_except_bookkeeping():
    fixed = LLMResponse(content="hi", stop_reason=StopReason.MAX_TOKENS, model="ignored")
    out = ScriptedLLM([fixed], model="m").complete(request())
    assert out.content == "hi" and out.stop_reason is StopReason.MAX_TOKENS and out.model == "m"
