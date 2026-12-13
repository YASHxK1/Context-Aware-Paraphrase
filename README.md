# Context-Aware Synonym Engine

An explainable Python application for conservative synonym suggestions. It uses
spaCy for tokenization, sentence boundaries, POS tags and named entities; NLTK
WordNet for candidate retrieval; scikit-learn for document-local salience; and
Sentence Transformers (`all-MiniLM-L6-v2`) for contextual similarity. FastAPI
serves both the web interface and `/suggest`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
# Install CPU-only PyTorch first to avoid pulling large CUDA libraries.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test,embeddings]'
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

Sentence Transformers loads the model at application startup on CPU by default.
The first startup downloads model weights and needs network access. Startup logs
report the selected model/device and fail with an actionable error if model
loading fails. To use CUDA, install a CUDA-enabled PyTorch build compatible with
the machine's NVIDIA driver, then set:

```sh
SYNONYM_DEVICE=cuda python -m uvicorn synonym_engine.api:app --reload
```

CPU remains the default; `SYNONYM_DEVICE=cuda` fails clearly rather than silently
falling back if CUDA is unavailable.

## Use

```python
from synonym_engine import SynonymEngine

engine = SynonymEngine()
result = engine.suggest("The quiet analyst reviewed the report.")
print(result.to_dict())  # suggestions and explanations; text unchanged by default
print(engine.suggest("The quiet analyst reviewed the report.",
                     apply_replacements=True).transformed_text)
```

Run `python -m uvicorn synonym_engine.api:app --reload` and open
`http://127.0.0.1:8000`. The model is loaded during startup. `GET /health`
reports model readiness and device. The JSON API accepts
`{"text":"A clear example sentence."}` at `POST /suggest`.

The UI exposes the two calibrated thresholds as sliders so you can trade
precision for coverage yourself; they default to the server's calibration and
can be reset. Clients can also pass `sentence_threshold` and `word_threshold` in
the request body, or read the defaults from `GET /config`.

## Algorithm and decisions

Original character spans are retained from spaCy, so edits reconstruct from the
source text and leave punctuation/spacing untouched. Candidate words come from
WordNet synsets restricted by POS. Named entities, stop words, non-content POS,
and a small conservative technical marker list are excluded.

Candidate retrieval is not a raw thesaurus dump. For each word the engine picks
the most frequent WordNet sense and only switches to a later sense when its
gloss matches the sentence by a wide embedding margin; WordNet antonyms and
capitalised proper-noun lemmas are dropped. A candidate is auto-applied only if
it also keeps the original inflection (so `is transforming` cannot become
`is translate`), passes the sentence-level and word-level semantic floors, and
is not flagged as technical. Capitalisation is preserved when a sentence-initial
word is replaced.

The primary semantic score is cosine similarity between the original sentence
and the candidate-substituted sentence, plus cosine similarity between the two
words. Grammar and readability only make small adjustments; they never override
the semantic cutoffs. Suggestions include score explanations; edits are opt-in.

Thresholds are kept in `synonym_engine/calibration.json` and are produced by
`scripts/calibrate_thresholds.py` from the labeled general-English and academic
candidate pairs in `tests/data/calibration_pairs.json`. The script selects a
sentence threshold meeting a 90% precision target and sets the word-level floor
to the median similarity of human-accepted pairs. Current calibration: sentence
0.967, word floor 0.652, score cutoff 0.972, precision 1.0, recall 0.5. Recall is
deliberately traded for precision. This is a small calibration set, not an
independent benchmark, so it is not a quality guarantee. Expand it with
human-labeled examples before production deployment.

Recompute the thresholds after changing the model or calibration data with
`python scripts/calibrate_thresholds.py`; review its precision/recall report
before accepting the generated calibration file.

If embeddings are explicitly disabled for a custom `CandidateRanker`, the
lexical fallback remains suggestion-only and **never auto-applies**. The
verification layer cannot guarantee factual entailment, grammar, or awkwardness;
review applied edits, especially in academic or technical writing.

## Evaluation

Run `pytest -q` for unit and full-pipeline tests on general and academic
paragraphs. The integration tests load the same model as the application. For
independent quality benchmarks, annotate held-out sentences across general,
academic, technical and business text and report top-k acceptance, semantic
similarity, grammatical acceptance, readability ratings and human acceptance
separately. No broad benchmark score is claimed for this starter implementation.

## Documentation

- [docs/user-guide.md](docs/user-guide.md) — using the web interface and reading statuses
- [docs/architecture.md](docs/architecture.md) — modules, data flow, extension points
- [docs/algorithm.md](docs/algorithm.md) — retrieval, scoring formula, gates, worked example
- [docs/evaluation.md](docs/evaluation.md) — calibration, retrieval benchmark, what is not measured
- [docs/api.md](docs/api.md) — endpoints, request/response schema, error codes
- [docs/operations.md](docs/operations.md) — install, CPU/CUDA, startup, troubleshooting
- [docs/decisions-and-limitations.md](docs/decisions-and-limitations.md) — trade-offs and known limits
