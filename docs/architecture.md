# Architecture

The engine is a small, CPU-friendly pipeline in which each stage has one job and
can be replaced independently. It is a library (`synonym_engine/`) with a FastAPI
transport and a static single-page UI.

## Module map

| Module | Responsibility |
| --- | --- |
| `processing.py` | spaCy tokenisation, sentence boundaries, POS tags, lemmas, entities, original character offsets |
| `importance.py` | select replaceable words: POS, stop words, entities, technical markers, document TF-IDF |
| `retrieval.py` | candidate generation from WordNet (`WordNetRetriever`), context-aware WSD (`ContextualWordNetRetriever`), embedding reranking (`EmbeddingRetriever`) |
| `ranking.py` | candidate scoring, semantic gates, threshold loading, model loading and device selection |
| `engine.py` | orchestration, replacement application, outcome classification |
| `verification.py` | post-edit checks and review warnings |
| `models.py` | immutable result objects (`CandidateSuggestion`, `Replacement`, `SuggestionResult`) |
| `api.py` | HTTP routes, startup model loading, health reporting |
| `static/index.html` | browser UI served at `/` |

## Request flow

```
text
  -> TextProcessor.analyze            tokens + offsets + sentence + POS + entity flags
  -> ImportanceScorer.scores          document-local salience
  -> ImportanceScorer.eligible        drop stop words, entities, technical markers, non-content POS
  -> retriever.retrieve               WordNet candidates for the intended sense
  -> CandidateRanker.rank             sentence similarity, word similarity, grammar, readability
  -> acceptance gates                 calibrated thresholds, inflection, POS, technical risk
  -> Engine                           apply accepted replacements from right to left
  -> VerificationEngine.verify        numeric-claim check and review warnings
  -> SuggestionResult                 original + transformed + explanations + status
```

Offsets are captured before any edit and used to rebuild the string, so
punctuation, spacing, and untouched text are preserved byte-for-byte. Replacements
are applied in descending offset order so earlier spans stay valid.

## Design decisions

**Library first, transport second.** The engine has no FastAPI dependency. The API
only adapts HTTP to `SynonymEngine.suggest()`.

**Retrieval and ranking are separate.** Candidate generation can be swapped
(WordNet, contextual WSD, embedding rerank) without touching scoring. This is
what makes the retrieval benchmark possible.

**Immutability at the boundary.** Suggestions and replacements are frozen
dataclasses; only returns are mutated. Callers can safely serialise them.

**Suggestions are always available; edits are opt-in.** The API defaults to
`apply_replacements: false`. Auto-application requires a much stricter gate than
display, so users can see weak candidates without accepting them.

**Model lifecycle is explicit.** The model is loaded during FastAPI startup, not
on first request, and `/health` reports whether it is ready. There is no silent
fallback to a different metric in the default configuration.

## Extension points

- New synonym source: implement `SynonymRetriever.retrieve(lemma, pos, context)`.
- New score: extend `CandidateRanker.rank()` and return a populated
  `CandidateSuggestion`.
- New verification check: add to `VerificationEngine.verify()`.
- Different model/device: `CandidateRanker(device="cuda")` or `SYNONYM_DEVICE=cuda`.
