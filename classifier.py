"""Sync and async Claude-backed message classifiers."""

from __future__ import annotations

import json
import os
from typing import Any

import anthropic
from pydantic import ValidationError

from models import (
    ClassificationError,
    ConfigurationError,
    TriageDecision,
    TriageMessage,
    TriageResult,
)
from prompts import SYSTEM_PROMPT

DEFAULT_MODEL = "claude-sonnet-4-6"


# ── Shared helpers ────────────────────────────────────────────────────────────

def _build_user_input(message: TriageMessage) -> str:
    """Wrap message text in XML delimiters to isolate untrusted content from the prompt."""
    return (
        f"Message ID: {message.id}\n"
        "The message to classify is between the XML tags below.\n"
        f"<message>\n{message.text}\n</message>"
    )


def _parse_response(raw: str, message_id: str) -> TriageResult:
    """
    Strip optional markdown fences, parse JSON, validate with Pydantic, and
    return a TriageResult with the caller's id — never the model's.
    """
    # Defensive: strip accidental markdown fences
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ClassificationError(f"Model returned invalid JSON: {exc}") from exc

    # Strip id if the model echoed it back — TriageDecision does not expect it
    data.pop("id", None)

    try:
        decision = TriageDecision(**data)
    except ValidationError as exc:
        raise ClassificationError(f"Model returned an invalid classification: {exc}") from exc

    return TriageResult.from_decision(message_id, decision)


# ── Synchronous classifier (CLI) ──────────────────────────────────────────────

class TriageClassifier:
    """
    Classify support messages synchronously using Claude.

    Accepts an optional ``client`` for testing with a fake Anthropic client
    (no real API calls needed in tests).
    """

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)

        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise ConfigurationError(
                    "ANTHROPIC_API_KEY is not set. Export it or add it to .env."
                )
            client = anthropic.Anthropic()

        self.client = client

    def classify(self, message: TriageMessage) -> TriageResult:
        """Classify one support message and return a validated TriageResult."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": _build_user_input(message)}],
            )
            raw = response.content[0].text.strip()
            return _parse_response(raw, message.id)

        except (ClassificationError, ConfigurationError):
            raise
        except anthropic.APIStatusError as exc:
            raise ClassificationError(
                f"Anthropic API error {exc.status_code}: {exc.message}"
            ) from exc
        except anthropic.APIError as exc:
            raise ClassificationError(f"Anthropic API error: {exc}") from exc

    def classify_text(self, message_id: str, text: str) -> TriageResult:
        """Convenience wrapper for callers that have raw strings."""
        return self.classify(TriageMessage(id=message_id, text=text))


# ── Async classifier (FastAPI) ────────────────────────────────────────────────

class AsyncTriageClassifier:
    """
    Classify support messages asynchronously using Claude.

    Uses ``anthropic.AsyncAnthropic`` so the event loop never blocks —
    required for FastAPI's ``asyncio.gather`` concurrent batch endpoint.
    """

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)

        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise ConfigurationError(
                    "ANTHROPIC_API_KEY is not set. Export it or add it to .env."
                )
            client = anthropic.AsyncAnthropic()

        self.client = client

    async def classify(self, message: TriageMessage) -> TriageResult:
        """Classify one support message asynchronously."""
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": _build_user_input(message)}],
            )
            raw = response.content[0].text.strip()
            return _parse_response(raw, message.id)

        except (ClassificationError, ConfigurationError):
            raise
        except anthropic.APIStatusError as exc:
            raise ClassificationError(
                f"Anthropic API error {exc.status_code}: {exc.message}"
            ) from exc
        except anthropic.APIError as exc:
            raise ClassificationError(f"Anthropic API error: {exc}") from exc

    async def classify_text(self, message_id: str, text: str) -> TriageResult:
        """Convenience wrapper for raw strings."""
        return await self.classify(TriageMessage(id=message_id, text=text))
