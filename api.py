#!/usr/bin/env python3
"""
api.py — Message Triage Agent · FastAPI web service
─────────────────────────────────────────────────────
Run:
    uvicorn api:app --reload

Then visit:
    http://localhost:8000/docs   ← interactive Swagger UI
    http://localhost:8000/redoc  ← ReDoc
"""

import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse

from classifier import AsyncTriageClassifier
from models import (
    ClassificationError,
    ConfigurationError,
    TriageMessage,
    TriageResult,
)


# ── App state ──────────────────────────────────────────────────────────────────

_classifier: AsyncTriageClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the classifier once at startup; fail fast if API key is missing."""
    global _classifier
    load_dotenv()
    try:
        _classifier = AsyncTriageClassifier()
    except ConfigurationError as exc:
        raise RuntimeError(str(exc)) from exc
    yield
    _classifier = None


# ── FastAPI app ────────────────────────────────────────────────────────────────

tags_metadata = [
    {"name": "triage", "description": "Classify support messages using Claude AI."},
    {"name": "health", "description": "Service liveness check."},
]

app = FastAPI(
    title="Message Triage Agent",
    description="""
Classify incoming customer-support messages using **Claude Sonnet** (Anthropic).

Each message is analysed for **category**, **priority**, **sentiment**, and a concise
**recommended action** for the support team. Output is always valid JSON.

---

### Category guide

| Value | When to use |
|---|---|
| `bug` | Something is broken or not functioning as expected |
| `billing` | Payments, invoices, charges, refunds, or subscription issues |
| `feature_request` | The user wants a new feature or product change |
| `how_to` | A usage or "how do I…" question |
| `complaint` | Dissatisfaction or escalation without a specific defect |
| `spam` | Promotional, irrelevant, or unsolicited content |

### Priority guide

| Value | When to use |
|---|---|
| `urgent` | Service down · user blocked · threatens churn · financial discrepancy |
| `normal` | Billing questions · moderate complaints · standard feature requests |
| `low` | How-to questions · positive feedback with minor request · spam |

---

### Quick start

```bash
# Single message
curl -X POST http://localhost:8000/triage \\
     -H "Content-Type: application/json" \\
     -d '{"id": "msg-001", "text": "Our dashboards are down since 7am."}'

# Batch — all 6 samples, runs concurrently
curl -X POST http://localhost:8000/triage/batch \\
     -H "Content-Type: application/json" \\
     -d @sample_messages.json
```
""",
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=tags_metadata,
    contact={"name": "MetaPower Solutions"},
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Redirect browser visits straight to the Swagger docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["health"], summary="Liveness check")
async def health():
    """Returns `200 OK` when the service is running and the API key is present."""
    return {"status": "ok", "model": "claude-sonnet-4-6"}


@app.post(
    "/triage",
    response_model=TriageResult,
    tags=["triage"],
    status_code=status.HTTP_200_OK,
    summary="Triage a single message",
    response_description="Structured triage classification",
)
async def triage_one(message: TriageMessage) -> TriageResult:
    """
    Classify **one** support message.

    Sends the message to Claude and returns a structured JSON triage with
    `category`, `priority`, `sentiment`, and a `requested_action` for the support team.
    """
    try:
        return await _classifier.classify(message)
    except ClassificationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


@app.post(
    "/triage/batch",
    response_model=list[TriageResult],
    tags=["triage"],
    status_code=status.HTTP_200_OK,
    summary="Triage multiple messages concurrently",
    response_description="List of classifications in input order",
)
async def triage_batch(messages: list[TriageMessage]) -> list[TriageResult]:
    """
    Classify a **batch** of support messages.

    All Claude API calls run **concurrently** with `asyncio.gather` — a batch of 6
    messages takes roughly the same wall-clock time as a single message.

    Maximum **20 messages** per request.
    """
    if not messages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one message.",
        )
    if len(messages) > 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Batch size limit is 20 messages per request.",
        )
    try:
        results = await asyncio.gather(*[_classifier.classify(m) for m in messages])
        return list(results)
    except ClassificationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
