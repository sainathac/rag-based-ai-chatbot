import pytest
from langchain_core.messages import AIMessage

from backend import VALID_INTENTS, classify_intent, parse_intent


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("GREETING", "GREETING"),
        ("greeting", "GREETING"),
        (" document ", "DOCUMENT"),
        ("DATETIME\n", "DATETIME"),
        ("OUT_OF_SCOPE", "OUT_OF_SCOPE"),
        ("capability.", "CAPABILITY"),
    ],
)
def test_parse_intent_accepts_valid(raw, expected):
    assert parse_intent(raw) == expected
    assert parse_intent(raw) in VALID_INTENTS


def test_parse_intent_rejects_garbage():
    with pytest.raises(ValueError):
        parse_intent("I think you should ask about the weather")


def test_classify_intent_parses_chain_reply(monkeypatch):
    class FakeChain:
        def invoke(self, payload):
            assert payload == {"question": "hi, how does Alice meet the Hatter?"}
            return AIMessage(content=" document.")

    monkeypatch.setattr("backend.classifier_chain", FakeChain())
    assert classify_intent("hi, how does Alice meet the Hatter?") == "DOCUMENT"


def test_classify_intent_propagates_gateway_failure(monkeypatch):
    class FakeChain:
        def invoke(self, payload):
            raise RuntimeError("LLM gateway returned 503")

    monkeypatch.setattr("backend.classifier_chain", FakeChain())
    with pytest.raises(RuntimeError):
        classify_intent("hi")
