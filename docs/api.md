# HTTP API

Base URL in local development: `http://127.0.0.1:8000`.

## `GET /`

Serves the single-page UI (`synonym_engine/static/index.html`). No parameters.

## `GET /health`

Reports whether the semantic model finished loading. Useful before sending
traffic or when a reverse proxy needs a readiness check.

```json
{
  "status": "ok",
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "device": "cpu",
  "embeddings_loaded": true
}
```

`status` is `"ok"` once the engine is attached to the app, otherwise
`"starting"`. The endpoint itself does not load the model.

## `GET /config`

Returns the calibrated gates so a client can display or adjust them.

```json
{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "device": "cpu",
  "embeddings_loaded": true,
  "sentence_threshold": 0.9668,
  "word_threshold": 0.6521,
  "apply_threshold": 0.9718
}
```

## `POST /suggest`

### Request

```json
{
  "text": "The quiet analyst reviewed the report.",
  "apply_replacements": false
}
```

| Field | Type | Rules |
| --- | --- | --- |
| `text` | string | required, 1–100,000 characters |
| `apply_replacements` | boolean | optional, default `false` |
| `sentence_threshold` | number or null | optional, 0.50–1.00 |
| `word_threshold` | number or null | optional, 0.00–0.95 |

When the thresholds are omitted, the calibrated values from
`synonym_engine/calibration.json` are used. When `sentence_threshold` is given,
the score cutoff is recomputed as `0.85 × sentence_threshold + 0.15`, the same
relationship used during calibration, so the two gates stay aligned. Overrides
are per request and never mutate the shared engine.

### Response (abridged)

```json
{
  "original_text": "The quiet analyst reviewed the report.",
  "transformed_text": "The quiet analyst reviewed the report.",
  "application_status": "disabled",
  "review_recommended": false,
  "replacements": [],
  "verification": {
    "meaning_preservation": "unchanged",
    "grammar_check": "not_automated",
    "awkwardness_check": "not_automated",
    "factual_claims_preserved": true,
    "changed_replacements": 0,
    "warnings": []
  },
  "suggestions": [
    {
      "original": "quiet",
      "candidate": "tranquil",
      "sentence": "The quiet analyst reviewed the report.",
      "score": 0.8412,
      "semantic_similarity": 0.9783,
      "lexical_similarity": 0.711,
      "grammatical_compatibility": 1.0,
      "contextual_relevance": 0.9783,
      "readability": 1.0,
      "technical_risk": 0.0,
      "reasons": [
        "semantic/context similarity: 0.98",
        "word-level semantic similarity: 0.71",
        "POS-compatible lexical candidate",
        "below calibrated confidence threshold (0.97)"
      ],
      "accepted": false
    }
  ]
}
```

Scores are rounded to four decimals in `CandidateSuggestion`. Suggestion numbers
here are illustrative; exact values depend on the model.

### `application_status`

| Value | Meaning |
| --- | --- |
| `disabled` | `apply_replacements` was false; nothing was edited |
| `no_candidates` | no eligible word produced candidates |
| `rejected` | candidates existed, none passed the gates |
| `applied` | one or more replacements were written |

### `replacements[]`

```json
{
  "start": 4,
  "end": 9,
  "original": "quiet",
  "replacement": "silent",
  "score": 0.9831
}
```

Offsets refer to `original_text`, so clients can highlight or revert edits.
`replacement` may differ in case from the candidate (sentence-initial words are
capitalised).

### Errors

| Status | When |
| --- | --- |
| 422 | body fails validation (empty text, text over 100,000 characters, wrong types, thresholds outside their ranges) |
| 503 | the engine cannot be constructed, e.g. Sentence Transformers or the model is unavailable |

Startup errors are logged with the model name and device; the process exits
rather than serving a degraded engine.

## Client notes

- The endpoint is synchronous and CPU-bound. Concurrent requests serialise on
  the shared model; use one worker per core via uvicorn if throughput matters.
- There is no authentication, rate limiting, or request queue. Put it behind a
  gateway before exposing it beyond localhost.
- First startup downloads model weights (~80 MB) from Hugging Face and needs
  network access.
