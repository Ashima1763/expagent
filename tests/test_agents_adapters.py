"""Tests for the Anthropic and OpenAI adapters.

The translation functions are pure, so they are checked against the documented request
and response shapes of each API without the SDKs or a network: SDK clients are replaced
by fakes that record the keyword arguments and return recorded-style responses (as dicts
and as attribute objects, the two forms the adapters accept). Constructing a client with
the real SDK is tested only where the ``llm`` extra is installed.
"""

import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from expagent.agents import (
    LLMClient,
    LLMError,
    LLMRequest,
    Message,
    ScriptedLLM,
    StopReason,
    Tool,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    run_tool_loop,
    tool_use,
)
from expagent.agents.adapters import (
    ERROR_PREFIX,
    AnthropicClient,
    OpenAIClient,
    from_anthropic_response,
    from_openai_response,
    to_anthropic_kwargs,
    to_openai_kwargs,
)

SCHEMA = {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}


class SquareArgs(BaseModel):
    x: float


SPEC = ToolSpec(name="square", description="Square a number.", parameters=SCHEMA)


def conversation() -> LLMRequest:
    """A conversation with every message shape: text, parallel tool calls, an error."""
    return LLMRequest(
        system="You are an analyst.",
        messages=(
            Message.user("Square 3 and 4."),
            Message.assistant(
                "Calling tools.",
                [
                    ToolCall(id="a", name="square", arguments={"x": 3}),
                    ToolCall(id="b", name="square", arguments={"x": 4}),
                ],
            ),
            Message.tool_result("a", "9"),
            Message.tool_result("b", "x must be a number", is_error=True),
            Message.assistant("One failed."),
            Message.user("Try again."),
        ),
        tools=(SPEC,),
        max_tokens=256,
        temperature=0.2,
    )


class FakeAnthropic:
    def __init__(self, response):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


class FakeOpenAI:
    def __init__(self, response):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def ns(value):
    """A recursive attribute object, like an SDK response.

    A tool_use block's ``input`` stays a dict, as it is in the Anthropic SDK.
    """
    if isinstance(value, dict):
        return SimpleNamespace(
            **{k: v if k == "input" else ns(v) for k, v in value.items()}
        )
    if isinstance(value, list):
        return [ns(v) for v in value]
    return value


class TestAnthropicRequest:
    def test_kwargs(self):
        kwargs = to_anthropic_kwargs(conversation(), "claude-test")
        assert kwargs["model"] == "claude-test"
        assert kwargs["system"] == "You are an analyst."
        assert kwargs["max_tokens"] == 256 and kwargs["temperature"] == 0.2
        assert kwargs["tools"] == [
            {"name": "square", "description": "Square a number.", "input_schema": SCHEMA}
        ]
        json.dumps(kwargs)  # plain JSON, nothing SDK-specific

    def test_messages_alternate_and_carry_blocks(self):
        msgs = to_anthropic_kwargs(conversation(), "m")["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
        assert msgs[0]["content"] == [{"type": "text", "text": "Square 3 and 4."}]
        assert msgs[1]["content"] == [
            {"type": "text", "text": "Calling tools."},
            {"type": "tool_use", "id": "a", "name": "square", "input": {"x": 3}},
            {"type": "tool_use", "id": "b", "name": "square", "input": {"x": 4}},
        ]
        # Both results for one assistant turn arrive in a single user message.
        assert msgs[2]["content"] == [
            {"type": "tool_result", "tool_use_id": "a", "content": "9", "is_error": False},
            {
                "type": "tool_result",
                "tool_use_id": "b",
                "content": "x must be a number",
                "is_error": True,
            },
        ]

    def test_tool_results_then_user_text_are_merged_in_order(self):
        req = LLMRequest(
            messages=(
                Message.user("q"),
                Message.assistant(tool_calls=[ToolCall(id="a", name="square")]),
                Message.tool_result("a", "1"),
                Message.user("and now?"),
            )
        )
        msgs = to_anthropic_kwargs(req, "m")["messages"]
        assert len(msgs) == 3
        assert [b["type"] for b in msgs[2]["content"]] == ["tool_result", "text"]
        assert msgs[1]["content"] == [
            {"type": "tool_use", "id": "a", "name": "square", "input": {}}
        ]

    def test_optional_fields_omitted(self):
        kwargs = to_anthropic_kwargs(LLMRequest(messages=(Message.user("q"),)), "m")
        assert "system" not in kwargs and "tools" not in kwargs


class TestAnthropicResponse:
    RAW = {
        "id": "msg_1",
        "model": "claude-test",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "hidden"},
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "toolu_1", "name": "square", "input": {"x": 5}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }

    @pytest.mark.parametrize("as_object", [False, True])
    def test_parses_dicts_and_objects(self, as_object):
        raw = ns(self.RAW) if as_object else self.RAW
        r = from_anthropic_response(raw)
        assert r.content == "Let me check." and r.model == "claude-test"
        assert r.stop_reason is StopReason.TOOL_USE
        assert r.tool_calls == (ToolCall(id="toolu_1", name="square", arguments={"x": 5}),)
        assert (r.usage.input_tokens, r.usage.output_tokens) == (120, 30)

    @pytest.mark.parametrize(
        "stop, expected",
        [
            ("end_turn", StopReason.END_TURN),
            ("stop_sequence", StopReason.END_TURN),
            ("max_tokens", StopReason.MAX_TOKENS),
            ("refusal", StopReason.REFUSAL),
            ("pause_turn", StopReason.OTHER),
            ("tool_use", StopReason.OTHER),  # claims tool use but has no tool block
        ],
    )
    def test_stop_reasons(self, stop, expected):
        raw = {"content": [{"type": "text", "text": "x"}], "stop_reason": stop}
        assert from_anthropic_response(raw).stop_reason is expected

    def test_missing_content_and_odd_input(self):
        with pytest.raises(LLMError):
            from_anthropic_response({"stop_reason": "end_turn"})
        raw = {
            "content": [{"type": "tool_use", "id": "t", "name": "square", "input": [1]}],
            "stop_reason": "tool_use",
        }
        call = from_anthropic_response(raw).tool_calls[0]
        assert call.arguments == {} and "expected an object" in call.parse_error

    def test_client_round_trip(self):
        fake = FakeAnthropic(self.RAW)
        client = AnthropicClient("claude-test", client=fake)
        assert isinstance(client, LLMClient)
        response = client.complete(conversation())
        assert response.tool_calls[0].name == "square"
        assert fake.calls[0] == to_anthropic_kwargs(conversation(), "claude-test")

    def test_model_required(self):
        with pytest.raises(ValueError):
            AnthropicClient("", client=FakeAnthropic(self.RAW))


class TestOpenAIRequest:
    def test_kwargs(self):
        kwargs = to_openai_kwargs(conversation(), "gpt-test")
        assert kwargs["model"] == "gpt-test"
        assert kwargs["max_completion_tokens"] == 256 and kwargs["temperature"] == 0.2
        assert kwargs["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "square",
                    "description": "Square a number.",
                    "parameters": SCHEMA,
                },
            }
        ]
        json.dumps(kwargs)

    def test_messages(self):
        msgs = to_openai_kwargs(conversation(), "m")["messages"]
        assert [m["role"] for m in msgs] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
            "assistant",
            "user",
        ]
        assert msgs[0] == {"role": "system", "content": "You are an analyst."}
        call = msgs[2]["tool_calls"][1]
        assert call == {
            "id": "b",
            "type": "function",
            "function": {"name": "square", "arguments": '{"x": 4}'},
        }
        assert msgs[3] == {"role": "tool", "tool_call_id": "a", "content": "9"}
        assert msgs[4]["content"] == ERROR_PREFIX + "x must be a number"
        assert msgs[5] == {"role": "assistant", "content": "One failed."}

    def test_tool_only_assistant_has_null_content(self):
        req = LLMRequest(
            messages=(
                Message.user("q"),
                Message.assistant(tool_calls=[ToolCall(id="a", name="square")]),
                Message.tool_result("a", "1"),
            )
        )
        msgs = to_openai_kwargs(req, "m")["messages"]
        assert msgs[1]["content"] is None and "system" not in [m["role"] for m in msgs]
        assert "tools" not in to_openai_kwargs(req, "m")


class TestOpenAIResponse:
    RAW = {
        "id": "chatcmpl-1",
        "model": "gpt-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "square", "arguments": '{"x": 5}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
    }

    @pytest.mark.parametrize("as_object", [False, True])
    def test_parses_dicts_and_objects(self, as_object):
        raw = ns(self.RAW) if as_object else self.RAW
        r = from_openai_response(raw)
        assert r.content == "" and r.model == "gpt-test"
        assert r.stop_reason is StopReason.TOOL_USE
        assert r.tool_calls == (ToolCall(id="call_1", name="square", arguments={"x": 5}),)
        assert (r.usage.input_tokens, r.usage.output_tokens) == (80, 12)

    @pytest.mark.parametrize(
        "arguments, error",
        [
            ('{"x": 5', "invalid JSON"),
            ("[1, 2]", "expected an object, got list"),
        ],
    )
    def test_bad_arguments_become_parse_errors(self, arguments, error):
        raw = json.loads(json.dumps(self.RAW))
        raw["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
        call = from_openai_response(raw).tool_calls[0]
        assert call.arguments == {} and error in call.parse_error

    def test_empty_arguments(self):
        raw = json.loads(json.dumps(self.RAW))
        raw["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = ""
        assert from_openai_response(raw).tool_calls[0].arguments == {}

    @pytest.mark.parametrize(
        "finish, expected",
        [
            ("stop", StopReason.END_TURN),
            ("length", StopReason.MAX_TOKENS),
            ("content_filter", StopReason.REFUSAL),
            ("something_new", StopReason.OTHER),
        ],
    )
    def test_finish_reasons(self, finish, expected):
        raw = {"choices": [{"finish_reason": finish, "message": {"content": "hi"}}]}
        r = from_openai_response(raw)
        assert r.stop_reason is expected and r.content == "hi"
        assert r.usage.total_tokens == 0

    def test_no_choices(self):
        with pytest.raises(LLMError):
            from_openai_response({"choices": []})

    def test_client_round_trip(self):
        fake = FakeOpenAI(self.RAW)
        client = OpenAIClient("gpt-test", client=fake)
        assert isinstance(client, LLMClient)
        assert client.complete(conversation()).tool_calls[0].id == "call_1"
        assert fake.calls[0] == to_openai_kwargs(conversation(), "gpt-test")


class _ScriptedProvider:
    """Serves Anthropic-shaped replies from a ScriptedLLM, to drive the loop end to end."""

    def __init__(self, llm: ScriptedLLM):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)
        self._llm = llm

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        response = self._llm.complete(LLMRequest(messages=(Message.user("x"),)))
        blocks = [{"type": "text", "text": response.content}] if response.content else []
        blocks += [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
            for c in response.tool_calls
        ]
        stop = "tool_use" if response.tool_calls else "end_turn"
        return {"content": blocks, "stop_reason": stop, "model": "fake"}


def test_loop_through_the_anthropic_adapter():
    """Tool results from the loop reach the provider as tool_result blocks."""
    registry = ToolRegistry([Tool("square", "Square.", SquareArgs, lambda a: a.x**2)])
    provider = _ScriptedProvider(
        ScriptedLLM([tool_use(("square", {"x": 7})), "49"], check_tools=False)
    )
    result = run_tool_loop(AnthropicClient("m", client=provider), "7 squared?", registry=registry)
    assert result.final_text == "49" and result.outcomes[0].value == 49.0
    second = provider.calls[1]["messages"]
    assert second[-1]["content"][0]["type"] == "tool_result"
    assert second[-1]["content"][0]["content"] == "49.0"


def test_real_anthropic_sdk_client():
    pytest.importorskip("anthropic")
    client = AnthropicClient("claude-test", api_key="test-key")
    assert client.model == "claude-test"


def test_real_openai_sdk_client():
    pytest.importorskip("openai")
    client = OpenAIClient("gpt-test", api_key="test-key")
    assert client.model == "gpt-test"
