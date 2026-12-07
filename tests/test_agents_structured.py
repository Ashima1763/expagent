"""Tests for parsing typed output out of free-text model replies."""

import json

import pytest
from pydantic import BaseModel, Field

from expagent.agents import StructuredOutputError, extract_json, parse_model, schema_instructions


class Verdict(BaseModel):
    decision: str = Field(pattern="^(ship|dont_ship|iterate)$")
    confidence: float = Field(ge=0, le=1)


class TestExtractJson:
    @pytest.mark.parametrize(
        "text",
        [
            '{"a": 1}',
            '  {"a": 1}\n',
            'Here you go:\n```json\n{"a": 1}\n```\nThanks.',
            '```\n{"a": 1}\n```',
            'The result is {"a": 1} as requested.',
            'Note {not json} then {"a": 1}',
        ],
    )
    def test_finds_the_object(self, text):
        assert extract_json(text) == {"a": 1}

    def test_nested_and_arrays(self):
        assert extract_json('x {"a": {"b": [1, {"c": "}"}]}} y') == {"a": {"b": [1, {"c": "}"}]}}
        assert extract_json("values: [1, 2, 3]") == [1, 2, 3]

    @pytest.mark.parametrize("text", ["", "no json here", '{"a": 1', "{'a': 1}"])
    def test_no_json(self, text):
        with pytest.raises(StructuredOutputError, match="no JSON"):
            extract_json(text)


class TestParseModel:
    def test_valid(self):
        v = parse_model('```json\n{"decision": "ship", "confidence": 0.9}\n```', Verdict)
        assert v == Verdict(decision="ship", confidence=0.9)

    def test_validation_errors_name_each_field(self):
        with pytest.raises(StructuredOutputError) as info:
            parse_model('{"decision": "launch", "confidence": 2}', Verdict)
        message = str(info.value)
        assert message.startswith("the JSON doesn't match Verdict")
        assert "decision:" in message and "confidence:" in message

    def test_not_an_object(self):
        with pytest.raises(StructuredOutputError, match="expected a JSON object.*list"):
            parse_model("[1, 2]", Verdict)


def test_schema_instructions_embed_the_schema():
    text = schema_instructions(Verdict)
    schema = json.loads(text[text.index("{"):])
    assert schema == Verdict.model_json_schema()
    assert "single JSON object" in text
