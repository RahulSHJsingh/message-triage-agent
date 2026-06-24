"""
Tests for TriageClassifier using a fake Anthropic client.
No real API calls are made — safe to run in CI without credentials.
"""

import json
from types import SimpleNamespace

import pytest

from classifier import TriageClassifier
from models import Category, ClassificationError, TriageMessage


# ── Fake Anthropic client ──────────────────────────────────────────────────────

class FakeMessages:
    """Records the last call kwargs and returns a canned text response."""

    def __init__(self, response_text: str) -> None:
        self._text = response_text
        self.last_kwargs: dict = {}

    def create(self, **kwargs) -> SimpleNamespace:
        self.last_kwargs = kwargs
        return SimpleNamespace(content=[SimpleNamespace(text=self._text)])


class FakeClient:
    def __init__(self, response_text: str) -> None:
        self.messages = FakeMessages(response_text)


def _json_response(**overrides) -> str:
    """Return a valid JSON classification string with optional field overrides."""
    base = {
        "category": "billing",
        "priority": "normal",
        "sentiment": "negative",
        "requested_action": "Refund the duplicate charge.",
    }
    return json.dumps({**base, **overrides})


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_classifier_preserves_caller_id():
    """The id in the result must always match what the caller passed in."""
    classifier = TriageClassifier(client=FakeClient(_json_response()), model="test")
    result = classifier.classify_text("original-id", "I was charged twice.")
    assert result.id == "original-id"


def test_classifier_ignores_id_echoed_by_model():
    """If the model echoes an id field, it must be discarded in favour of the caller's id."""
    response = json.dumps({
        "id": "wrong-id",
        "category": "billing",
        "priority": "normal",
        "sentiment": "negative",
        "requested_action": "Refund the duplicate charge.",
    })
    classifier = TriageClassifier(client=FakeClient(response), model="test")
    result = classifier.classify_text("correct-id", "I was charged twice.")
    assert result.id == "correct-id"


def test_classifier_strips_markdown_fences():
    """The parser must handle accidental ```json ... ``` wrapping."""
    inner = _json_response(
        category="how_to",
        priority="low",
        sentiment="neutral",
        requested_action="Send the workspace invitation guide.",
    )
    fenced = f"```json\n{inner}\n```"
    classifier = TriageClassifier(client=FakeClient(fenced), model="test")
    result = classifier.classify_text("msg-005", "How do I invite a teammate?")
    assert result.category == Category.HOW_TO


def test_classifier_raises_on_invalid_json():
    classifier = TriageClassifier(client=FakeClient("not json at all"), model="test")
    with pytest.raises(ClassificationError, match="invalid JSON"):
        classifier.classify_text("msg-001", "Something broke.")


def test_classifier_raises_on_invalid_category():
    response = _json_response(category="unknown_category")
    classifier = TriageClassifier(client=FakeClient(response), model="test")
    with pytest.raises(ClassificationError, match="invalid classification"):
        classifier.classify_text("msg-001", "Something.")


def test_classifier_uses_correct_model():
    """The model name passed to __init__ must be forwarded to the API call."""
    client = FakeClient(_json_response())
    classifier = TriageClassifier(client=client, model="custom-model-xyz")
    classifier.classify_text("msg-001", "Something broke.")
    assert client.messages.last_kwargs["model"] == "custom-model-xyz"


def test_classifier_wraps_message_in_xml_delimiters():
    """Message text must appear inside <message> tags in the user turn."""
    client = FakeClient(_json_response())
    classifier = TriageClassifier(client=client, model="test")
    classifier.classify_text("msg-001", "Dashboards are down.")
    user_content = client.messages.last_kwargs["messages"][0]["content"]
    assert "<message>" in user_content
    assert "Dashboards are down." in user_content
