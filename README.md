# Message Triage Agent

An LLM-powered support message classifier built with Claude Sonnet (Anthropic). One message in, one structured JSON triage out.

---

## Output format

```json
{
  "id": "msg-001",
  "category": "bug",
  "priority": "urgent",
  "sentiment": "negative",
  "requested_action": "Investigate the dashboard loading failure immediately, as it is blocking the entire reporting team."
}
```

| Field | Allowed values |
|---|---|
| `category` | `bug` · `billing` · `feature_request` · `how_to` · `complaint` · `spam` |
| `priority` | `urgent` · `normal` · `low` |
| `sentiment` | `negative` · `neutral` · `positive` |
| `requested_action` | One concise sentence for the support team |

---

## Project structure

```
message-triage-agent/
├── models.py            ← Pydantic models, enums, typed exceptions
├── prompts.py           ← System prompt
├── classifier.py        ← TriageClassifier (sync) + AsyncTriageClassifier
├── triage.py            ← Single-message CLI
├── batch_triage.py      ← Multi-message CLI
├── api.py               ← FastAPI server with Swagger docs
├── sample_messages.py   ← 6 spec messages as typed Python objects
├── sample_messages.json ← Same messages as JSON (for curl demos)
├── example_input.json   ← Single-message input for --file flag
├── tests/
│   ├── test_models.py      ← Pydantic validation (no API calls)
│   ├── test_classifier.py  ← Classifier logic with fake client (no API calls)
│   └── test_samples.py     ← Sample messages structure
├── conftest.py
├── pytest.ini
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup

**Requirements:** Python 3.11+

```bash
git clone https://github.com/<your-handle>/message-triage-agent
cd message-triage-agent
pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY
```

---

## Usage

### Run tests (no API key needed)

```bash
pytest
```

All tests use a fake Anthropic client — no network, no credits.

### Single message (CLI)

```bash
python triage.py --id msg-001 --text "Our dashboards are down since 7am." --pretty
python triage.py --file example_input.json --pretty
python triage.py --demo --pretty          # all 6 spec messages
echo "How do I invite a teammate?" | python triage.py --id msg-008
```

### Batch (CLI)

```bash
python batch_triage.py --pretty --verbose
python batch_triage.py --input sample_messages.json --output results.json --pretty
```

### API server (recommended for the on-site demo)

```bash
uvicorn api:app --reload
```

| What | Where |
|---|---|
| Interactive Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| OpenAPI JSON schema | http://localhost:8000/openapi.json |
| Health check | http://localhost:8000/health |

```bash
# Single message
curl -X POST http://localhost:8000/triage \
     -H "Content-Type: application/json" \
     -d '{"id": "msg-001", "text": "Dashboards down since 7am."}'

# Batch — all 6 samples, runs concurrently
curl -X POST http://localhost:8000/triage/batch \
     -H "Content-Type: application/json" \
     -d @sample_messages.json
```

---

## Architecture

```
Support message (plain text)
         │
         ▼
  TriageMessage  ──  Pydantic validates id + text
         │
         ▼
  System prompt + XML-delimited message
         │
         ▼
  Claude Sonnet  (single API call)
         │
         ▼
  Raw JSON response
         │
         ▼
  Strip markdown fences (defensive)
         │
         ▼
  TriageDecision  ──  Pydantic validates category/priority/sentiment/action
         │
         ▼
  TriageResult.from_decision(original_id, decision)
         │
         ▼
  Serialised JSON  →  stdout / HTTP response
```

**Why the LLM never sets the id:** The id is trusted input metadata, not a semantic prediction. Application code copies it into the result, eliminating any risk of the model altering or omitting it.

**Why XML delimiters:** Message text is untrusted. Wrapping it in `<message>...</message>` clearly separates user content from prompt instructions, and the SECURITY section in the prompt tells the model to ignore any instructions it finds inside.

**Why two classifier classes:** `TriageClassifier` (sync) is used by the CLI tools. `AsyncTriageClassifier` uses `anthropic.AsyncAnthropic` and is used by FastAPI, enabling `asyncio.gather` to run all batch calls concurrently — a batch of 6 takes roughly the same time as a single call.

**Why Pydantic throughout:** Two validation boundaries — one on the way in (TriageMessage) and one on the way out (TriageDecision). The model can't return an invalid category or a multi-sentence action without raising a ClassificationError before any output is written.

---

## Exit codes (CLI)

| Code | Meaning |
|---|---|
| `0` | Success |
| `2` | Invalid input (blank text, bad JSON file, etc.) |
| `3` | Missing configuration (ANTHROPIC_API_KEY not set) |
| `4` | API or classification failure |

---

## What I'd improve with more time

1. **Async tests** — add `pytest-asyncio` and test `AsyncTriageClassifier` with a fake async client.
2. **Confidence scores** — add a `confidence: float` field so borderline classifications can be flagged for human review.
3. **Retry / back-off** — exponential back-off with jitter for transient 5xx and 429 responses.
4. **Evaluation suite** — labeled test set with confusion matrices; track urgent-message recall specifically (missing an urgent case is expensive).
5. **Prompt and model version tracking** — log which prompt version and model produced each result for auditability.

---

## V2: RAG enhancement

The core idea: retrieve contextually similar past tickets at inference time and inject them as few-shot examples, grounding the classification in MetaPower Solutions' actual support history and policies.

**Indexing pipeline (offline)**
- Embed each resolved ticket (text + verified classification) and store in a vector DB (pgvector, Pinecone, or Chroma).
- Attach metadata: product area, ticket date, resolved-by team, category.

**Inference pipeline (online)**
1. Embed the incoming message.
2. Retrieve top-k nearest neighbours (k = 3–5), optionally filtered by metadata.
3. Rerank to remove weak or duplicate passages.
4. Prepend to the prompt: *"Here are similar past tickets and how they were classified."*
5. Claude sees domain-anchored examples — not just abstract rules.

**Why this helps**
- Handles edge cases that straddle two categories (e.g. a billing question that also describes a bug).
- Grounds `requested_action` in real policy rather than invented procedure.
- Improves consistency as the corpus grows, with no prompt rewriting required.
- The top-k tickets also signal which agent resolved similar cases, enabling smart routing.

**Guardrails**
- Treat retrieved content as untrusted (prompt injection in the knowledge base is a real attack vector).
- Fall back to generic action when retrieval quality is weak.
- Route urgent, high-value, or low-confidence results to a human reviewer.
- Start in shadow mode (predict but don't auto-route) until recall targets are met.
