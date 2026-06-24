"""Tests for the sample messages constant — no API calls."""

from sample_messages import SAMPLE_MESSAGES


def test_six_sample_messages():
    assert len(SAMPLE_MESSAGES) == 6


def test_all_ids_are_unique():
    ids = [m.id for m in SAMPLE_MESSAGES]
    assert len(set(ids)) == len(ids), "Duplicate message IDs found"


def test_all_messages_have_non_empty_text():
    for msg in SAMPLE_MESSAGES:
        assert msg.text.strip(), f"{msg.id} has empty text"


def test_ids_follow_expected_convention():
    for msg in SAMPLE_MESSAGES:
        assert msg.id.startswith("msg-"), f"{msg.id} doesn't follow msg-NNN convention"
