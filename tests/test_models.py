"""Tests for Pydantic model validation — no API calls, no network."""

import pytest
from pydantic import ValidationError

from models import Category, Priority, TriageDecision, TriageMessage, TriageResult


def test_message_rejects_blank_text():
    with pytest.raises(ValidationError):
        TriageMessage(id="msg-001", text="   ")


def test_message_rejects_multiline_id():
    with pytest.raises(ValidationError):
        TriageMessage(id="msg\n001", text="Hello.")


def test_message_rejects_extra_fields():
    with pytest.raises(ValidationError):
        TriageMessage(id="msg-001", text="Hello.", injected="extra")


def test_decision_rejects_unknown_category():
    with pytest.raises(ValidationError):
        TriageDecision(
            category="other",
            priority="normal",
            sentiment="neutral",
            requested_action="Review the message.",
        )


def test_decision_rejects_unknown_priority():
    with pytest.raises(ValidationError):
        TriageDecision(
            category="bug",
            priority="critical",
            sentiment="negative",
            requested_action="Fix it.",
        )


def test_requested_action_is_normalised():
    """Whitespace is collapsed and a trailing period is added if missing."""
    decision = TriageDecision(
        category="how_to",
        priority="low",
        sentiment="neutral",
        requested_action="  Send   the workspace invitation instructions  ",
    )
    assert decision.requested_action == "Send the workspace invitation instructions."


def test_requested_action_rejects_multiple_sentences():
    with pytest.raises(ValidationError):
        TriageDecision(
            category="bug",
            priority="urgent",
            sentiment="negative",
            requested_action="Investigate the outage. Contact the customer.",
        )


def test_requested_action_accepts_existing_punctuation():
    decision = TriageDecision(
        category="billing",
        priority="normal",
        sentiment="negative",
        requested_action="Refund the duplicate charge.",
    )
    assert decision.requested_action.endswith(".")


def test_result_from_decision_preserves_all_fields():
    decision = TriageDecision(
        category="billing",
        priority="normal",
        sentiment="negative",
        requested_action="Refund the duplicate charge.",
    )
    result = TriageResult.from_decision("msg-002", decision)
    assert result.id == "msg-002"
    assert result.category == Category.BILLING
    assert result.priority == Priority.NORMAL
    assert result.requested_action == "Refund the duplicate charge."
