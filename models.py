"""Validated input/output models and typed exceptions for the triage agent."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Enums ─────────────────────────────────────────────────────────────────────

class Category(StrEnum):
    BUG             = "bug"
    BILLING         = "billing"
    FEATURE_REQUEST = "feature_request"
    HOW_TO          = "how_to"
    COMPLAINT       = "complaint"
    SPAM            = "spam"


class Priority(StrEnum):
    URGENT = "urgent"
    NORMAL = "normal"
    LOW    = "low"


class Sentiment(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL  = "neutral"
    POSITIVE = "positive"


# ── Pydantic models ───────────────────────────────────────────────────────────

class TriageMessage(BaseModel):
    """A single incoming support message — validated before it touches the LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id:   str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=10_000)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("id must be a single line")
        return value


class TriageDecision(BaseModel):
    """Fields inferred by the LLM. Deliberately excludes id — that is trusted input, not a prediction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category:         Category
    priority:         Priority
    sentiment:        Sentiment
    requested_action: str = Field(min_length=1, max_length=200)

    @field_validator("requested_action")
    @classmethod
    def validate_requested_action(cls, value: str) -> str:
        action = re.sub(r"\s+", " ", value).strip()
        # Reject multiple sentences (a period/bang/question mark before the final char)
        if any(mark in action[:-1] for mark in ".!?"):
            raise ValueError("requested_action must contain exactly one concise sentence")
        # Ensure it ends with punctuation
        if action and action[-1] not in ".!?":
            action += "."
        return action


class TriageResult(BaseModel):
    """Complete triage object returned to the caller — matches the spec's JSON contract exactly."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id:               str
    category:         Category
    priority:         Priority
    sentiment:        Sentiment
    requested_action: str

    @classmethod
    def from_decision(cls, message_id: str, decision: TriageDecision) -> "TriageResult":
        return cls(id=message_id, **decision.model_dump())


# ── Exceptions ────────────────────────────────────────────────────────────────

class TriageError(RuntimeError):
    """Base error for the triage agent."""


class ConfigurationError(TriageError):
    """Raised when required configuration (e.g. ANTHROPIC_API_KEY) is missing."""


class ClassificationError(TriageError):
    """Raised when a message cannot be classified (API error, bad JSON, invalid schema)."""
