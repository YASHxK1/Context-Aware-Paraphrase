# Decisions and limitations

A short record of what was chosen, what was rejected, and what the system cannot
do. Numbers referenced here come from `docs/evaluation.md`.

## Decisions

**WordNet over a thesaurus dump.** WordNet gives sense-labelled synonym sets and
antonym links, which the ranker uses to reject opposites and rare senses. A flat
synonym list cannot do that.

**Sentence Transformers as a hard dependency of the default engine.** An earlier
version silently fell back to character-level similarity. That fallback is capped
below the auto-apply threshold, so it could never edit anything, and the failure
was invisible to users. The default engine now loads `all-MiniLM-L6-v2` at
startup and fails loudly if it cannot. Character similarity remains available
only via an explicitly constructed `CandidateRanker(load_embeddings=False)`,
and that mode never auto-applies.

**Two semantic signals, not one.** Sentence-only similarity saturates: swapping
one word in a long sentence barely moves the vector, so `healthcare industry →
healthcare manufacture` scored ~0.99. Adding a word-level floor fixed the worst
cases. Neither signal alone is sufficient; antonyms still look distributionally
similar and are handled by WordNet antonym links instead.

**Most-frequent sense, wide margin.** Embedding-based sense disambiguation on
glosses was tested. It preferred the wrong sense for *industry* (manufacturing
over commercial activity) at both sentence and local-window granularity, and
preferred the `erudition` sense of *learning*. Rather than tune a noisy signal,
the retriever keeps the dominant sense and only switches when a later sense wins
by a 0.20 margin. This increased safety and reduced candidate count.

**Inflection blocks auto-application.** Literal substitution replaces a token
with a candidate string. `is transforming → is translate` is ungrammatical, so
inflected source tags are suggestion-only. Lemma-restoring (conjugating the
candidate to match the source tag) is deliberately out of scope: it is easy to
get subtly wrong and would need its own verification.

**Capitalisation is preserved.** Replacing a sentence-initial word must not
lower-case it, so the source token's initial capital is mirrored onto the
replacement.

**Explicit outcome status.** One ambiguous “nothing was applied” message hid
four different situations. `application_status` makes the reason machine-readable
and the UI prints the matching explanation.

**Opt-in edits, always flagged for review.** `apply_replacements` defaults to
false. Accepted edits still set `review_recommended: true`; similarity is
evidence, not entailment.

## Limitations

- **Calibration is small.** 30 pairs, 7 accepted examples, precision 1.0, recall
  0.5. This is enough to set cut-offs, not to claim accuracy. It needs a held-out
  human-annotated set across general, academic, technical, and business text.
- **Recall is halved on purpose.** Many correct synonyms sit below the word floor
  (`observed → noted` scores 0.24). They still appear as suggestions, just not as
  automatic edits.
- **Sentence embeddings cannot judge single-word meaning drift.** A 0.967
  sentence threshold is strict mostly as a sanity gate; the word floor does the
  real work. Long sentences remain the hardest case.
- **Stylistic awkwardness survives.** `journey → journeying` is a valid WordNet
  noun synonym and can pass. No collocation model is in place.
- **Grammar is not checked after substitution.** `VerificationEngine` reports
  `grammar_check: "not_automated"`. There is no parser-based validator.
- **Factual verification is numeric only.** `factual_claims_preserved` compares
  numeric tokens; it cannot detect a changed causal claim or a dropped qualifier.
- **TF-IDF is document-local.** With one document, IDF is constant, so salience
  is normalised term frequency. A real IDF needs a reference corpus.
- **Technical-term detection is a short blocklist.** It is not a terminology
  model and will miss domain terms outside the list.
- **Character-level similarity is a fallback, not semantics.** It exists for
  offline use and never drives auto-application.
- **No API hardening.** No auth, rate limiting, request queue, or multi-user
  isolation. CPU inference serialises concurrent requests.
- **No batch endpoint.** One text per request; large documents are processed as
  a single unit.

## Removed or avoided

- **Non-embedding auto-apply.** Removed: mathematically unreachable, and unsafe.
- **Silent model fallback.** Removed: produced misleading “no replacements”
  output.
- **All-sense WordNet expansion as default.** Replaced by contextual retrieval;
  retained as a benchmark/comparison class.
- **Out-of-context POS re-tagging of candidates.** Tried and removed: spaCy tags
  isolated words badly (`analyse` → `PROPN`, `journeying` → `NOUN`), so it
  rejected valid candidates.
