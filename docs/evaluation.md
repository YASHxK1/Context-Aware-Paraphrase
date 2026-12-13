# Evaluation

Everything here is measured on this machine with the shipped configuration
(`all-MiniLM-L6-v2`, CPU). Nothing is estimated.

## Calibration set

`tests/data/calibration_pairs.json` contains 30 labeled pairs: 14 human-accepted
substitutions and 16 deliberately bad ones, split across general English and
academic writing. Bad pairs include antonyms (`quiet → noisy`), near-misses
(`brief → lengthy`), and plausible-but-wrong verbs (`demonstrates → conceals`,
`identify → eliminate`).

Example rows:

| Domain | Sentence | Source | Candidate | Accepted |
| --- | --- | --- | --- | --- |
| general | The room was quiet during the meeting. | quiet | silent | yes |
| general | The room was quiet during the meeting. | quiet | noisy | no |
| academic | The study demonstrates a strong association… | demonstrates | shows | yes |
| academic | The study demonstrates a strong association… | demonstrates | conceals | no |

## Threshold calibration

`python scripts/calibrate_thresholds.py` sweeps the sentence-similarity cut-off
and keeps the lowest threshold whose precision is ≥ 0.90 **in every domain**,
then derives the score cut-off from the documented weights and sets the
word-similarity floor to the median of human-accepted pairs.

Generated `synonym_engine/calibration.json`:

| Metric | Value |
| --- | --- |
| Sentence threshold | 0.9668 |
| Word threshold | 0.6521 |
| Score threshold | 0.9718 |
| Precision (accepted subset) | 1.000 |
| Precision general / academic | 1.000 / 1.000 |
| Recall | 0.500 |
| Accepted examples | 7 / 14 |

Interpretation: on the calibration set, nothing wrong is auto-applied, at the
cost of missing half of the acceptable substitutions. That trade is intentional
for an auto-edit feature.

### Calibration caveats

- 30 pairs is a **calibration** set, not a benchmark. It sets cut-offs; it does
  not estimate general accuracy.
- It is not independent of the retriever: the pairs were written for this domain.
- Precision 1.0 on 7 accepted examples is a very small sample. Treat it as
  “no known false positives”, not “1% error rate”.

## Retrieval benchmark

`python scripts/benchmark_retrieval.py`, run over the 14 accepted pairs:

| Retriever | Recall@k | Top-1 recall | Avg candidates | Max |
| --- | --- | --- | --- | --- |
| WordNet, all senses | 0.286 | 0.071 | 2.6 | 13 |
| Contextual WSD (default) | 0.214 | 0.143 | 0.6 | 3 |
| WordNet + embedding rerank | 0.286 | 0.143 | 2.6 | 13 |

Reading this:

- Recall@k is low because the engine deliberately restricts to the dominant
  sense; many hand-picked good synonyms live in secondary senses.
- The WSD retriever returns **4× fewer candidates** on average and improves
  top-1 ranking, which is what matters when ranking is the expensive stage.
- The embedding rerank keeps full recall and doubles top-1 precision over raw
  WordNet — it is the better choice if you prefer suggestions over safety.

Low absolute recall is expected: WordNet's direct synonym sets are small, and
the benchmark only asks whether the *specific* labeled word is returned, not
whether any acceptable word is returned.

## End-to-end behaviour

`tests/test_pipeline.py` runs the production configuration on a general and an
academic paragraph. Verified properties: the model really loads, device is CPU,
original text is unchanged when replacements are off, candidates are produced,
and every suggestion carries a sentence, a sentence-level similarity in `[0,1]`,
and explanations.

Manual spot checks on a technical healthcare paragraph:

| Version | Applied edits | Example problem |
| --- | --- | --- |
| Before gates | 17 | `healthcare industry → healthcare manufacture`, `is transforming → is translate` |
| After gates | 2 | none observed in the transformed sentence |

Current output: `analyze → examine`, `enormous → tremendous`.

## What is not measured

- **Human acceptance rate** on a held-out corpus. Requires annotators.
- **Grammatical correctness** after substitution. No parser-based validator.
- **Factual entailment.** Only numeric-token comparison is automated.
- **Business and legal writing.** Not represented in the calibration set.
- **Readability deltas** (e.g. Flesch). Not computed.

## How to run everything

```bash
source .venv/bin/activate
pytest -q                              # 15 tests
python scripts/calibrate_thresholds.py # rewrite calibration.json
python scripts/benchmark_retrieval.py  # retrieval comparison
```

To build a real benchmark, add a held-out file with the same schema, keep it out
of calibration, and report top-k acceptance, semantic similarity, grammatical
acceptance, readability, and human acceptance separately.
