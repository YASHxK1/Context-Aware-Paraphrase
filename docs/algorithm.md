# Algorithm

This document explains what the engine actually computes and why. It is not a
wrapper around a synonym dictionary: candidates are retrieved, sense-filtered,
scored in context, and gated before any edit is applied.

## 1. Analysis

`TextProcessor` runs `en_core_web_sm` and records, per token: text, lemma,
universal POS, fine tag, character span, containing sentence, stop-word flag,
and named-entity flag. Punctuation and whitespace are skipped. The original text
is never re-serialised, so offsets are the source of truth for reconstruction.

## 2. Replaceable-word selection

A token is eligible only if **all** hold:

- POS is `NOUN`, `VERB`, `ADJ`, or `ADV`
- alphabetic, longer than two characters
- not a spaCy stop word
- not part of a named entity (people, organisations, places, etc.)
- lemma not in the technical-marker list (`api`, `sql`, `algorithm`, …)

Salience comes from a scikit-learn TF-IDF fit over the document's content
lemmas. Tokens with zero weight are dropped. Note: with a single document IDF is
constant, so this behaves as normalised term frequency. It is a prioritisation
signal, not a corpus-level importance claim.

## 3. Candidate retrieval

Three interchangeable retrievers exist.

### `WordNetRetriever` — baseline

Returns every lemma in every WordNet synset of the lemma restricted to the POS
noun/verb/adjective/adverb. No sense distinction: the classic “dictionary
synonyms are not interchangeable” trap.

### `ContextualWordNetRetriever` — default with embeddings

For the top synsets of the lemma, build a descriptor from the synset gloss plus
up to two examples. Embed the sentence and each descriptor; keep the most
frequent (first) sense and only add a later sense if its gloss beats the first
by `sense_margin = 0.20`. Then:

- drop lemmas that are WordNet antonyms of the selected synset
- drop capitalised lemmas (proper nouns such as `New`)
- drop the source lemma itself

The wide margin is deliberate. Small gloss-similarity differences proved
unreliable (for example the “manufacturing” sense of *industry* scored higher
than the commercial sense in a healthcare sentence), so the conservative rule
prefers the dominant sense.

### `EmbeddingRetriever` — rerank

Takes the full WordNet candidate set and reranks it by the cosine similarity
between the original sentence and the sentence with the candidate substituted.
Kept for comparison and experimentation.

## 4. Scoring

Each candidate is embedded twice: once at sentence level and once as a bare
word.

```
sentence_similarity = cos(embed(sentence), embed(sentence with candidate))
word_similarity     = cos(embed(source_word), embed(candidate))
grammar             = is_alpha × (1.0 if tag has no inflection else 0.55)
readability         = 1.0 if candidate has ≤ 2 words else 0.5
technical_risk      = 1.0 if flagged technical else 0.0

score = 0.85 × sentence_similarity
      + 0.10 × grammar
      + 0.05 × readability
      - 0.50 × technical_risk
```

Semantics dominate. Grammar and readability can only nudge the score; they can
never rescue a candidate whose meaning changed.

## 5. Acceptance gates

A candidate is auto-applied only if **all** are true:

| Gate | Value | Source |
| --- | --- | --- |
| Embeddings loaded | required | `CandidateRanker.embeddings_loaded` |
| `score` | ≥ 0.9718 | calibration |
| sentence similarity | ≥ 0.9668 | calibration |
| word similarity | ≥ 0.6521 | calibration |
| candidate is alphabetic | required | form check |
| inflection preserved | required | tag check |
| technical risk | 0 | marker check |

Inflection matters because substitution is literal: `is transforming` must not
become `is translate`. Tags `NNS, VBD, VBG, VBN, VBZ, JJR, JJS` are treated as
inflected and are suggestion-only.

### Per-request threshold overrides

`SynonymEngine.suggest(..., sentence_threshold=..., word_threshold=...)` and the
`/suggest` request body can replace the calibrated sentence and word floors for a
single request. Allowed ranges are 0.50–1.00 and 0.00–0.95. The score cutoff
follows the sentence override as `0.85 × sentence + 0.15`. The other gates
(inflection, technical risk, embeddings loaded) are not adjustable: they protect
grammar and meaning, not strictness.

## 6. Budget the edits, then rebuild

Accepted replacements are collected with their original offsets, capitalisation
is mirrored when the source token starts a sentence, and edits are applied from
the end of the string backwards. This yields a side-by-side original and
transformed text without disturbing anything else.

## 7. Outcome classification

The API reports exactly one of:

- `disabled` — the caller did not request replacements
- `no_candidates` — no eligible word produced any candidate
- `rejected` — candidates existed but none cleared the gates
- `applied` — at least one replacement was written

That distinction is what the UI renders, instead of one ambiguous message.

## 8. Verification

`VerificationEngine` compares the numeric tokens of the original and transformed
text. If they differ, `factual_claims_preserved` is false and a warning is
attached. Grammar and awkwardness are explicitly reported as `not_automated`.
Any applied edit sets `review_recommended = true`: similarity scores are evidence,
not proof of meaning preservation.

## Worked example

Input: *“Machine learning algorithms analyze enormous amounts of medical data.”*

- `learning` — noun sense chosen; candidate `acquisition` has word similarity
  0.447, below the 0.652 floor → rejected.
- `enormous` — `tremendous` scores 0.705 word / 0.99 sentence → applied.
- `analyze` — `analyse` (British spelling) scores 0.865 word → applied.

Output: *“Machine learning algorithms analyse tremendous amounts of medical
data.”* with two explained replacements.
