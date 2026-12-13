# Operations

## Environment setup

```bash
cd ~/suman
python3 -m venv .venv
source .venv/bin/activate

# CPU-only PyTorch first: avoids the multi-GB CUDA dependency set.
python -m pip install --no-cache-dir torch \
  --index-url https://download.pytorch.org/whl/cpu

python -m pip install --no-cache-dir -e '.[test,embeddings]'
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

Verify:

```bash
python -c "import torch, sentence_transformers, spacy; print('OK')"
```

## Running

Always launch with the virtual environment's interpreter so pip-installed
packages are used:

```bash
cd ~/suman
source .venv/bin/activate
python -m uvicorn synonym_engine.api:app --reload
```

Open <http://127.0.0.1:8000>. Interactive schema docs are at `/docs`.

Do **not** run the system `uvicorn` from `apt`: it uses system Python and will
fail with `ModuleNotFoundError: No module named 'sklearn'` or `'torch'`.

## Device selection

CPU is the default. For CUDA:

```bash
SYNONYM_DEVICE=cuda python -m uvicorn synonym_engine.api:app
```

`SYNONYM_DEVICE=cuda` fails loudly when CUDA is unavailable; it never silently
falls back to CPU. Any other value raises `ValueError`.

## Startup behaviour

- The model loads during FastAPI startup and a one-sentence inference runs to
  confirm usable weights.
- On success the log shows the model name and device.
- On failure the traceback names the missing package or model, and the process
  exits. `/health` never reports a model that failed to load.
- First run downloads `all-MiniLM-L6-v2` (~80 MB) to the Hugging Face cache.
  Set `HF_TOKEN` if you hit rate limits.

## Testing and calibration

```bash
pytest -q
python scripts/calibrate_thresholds.py
python scripts/benchmark_retrieval.py
```

The pipeline tests load the real model, so they need the same dependencies as
the server. They take ~10–15 s on CPU.

`calibrate_thresholds.py` rewrites `synonym_engine/calibration.json`. Review the
printed precision/recall before committing. The server must be restarted to pick
up a new calibration file because thresholds are read when the ranker is built.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No module named 'sklearn'` / `'torch'` | system `uvicorn`, or missing install | activate `.venv`, `python -m uvicorn …` |
| `Disk quota exceeded` during install | pip pulled CUDA wheels | install CPU torch first, `pip cache purge` |
| `Application startup failed` with a model error | no network, bad cache, wrong device | check logs, retry, set `SYNONYM_DEVICE=cpu` |
| `GET /health` returns 404 | older process without the route | restart the server |
| Text never changes | toggle off, or all candidates rejected | check `application_status` in the response |
| Everything reported `rejected` | embeddings not loaded (custom fallback ranker) | use the default engine; the fallback never auto-applies |

## Resource expectations

- Idle memory: roughly 400–600 MB with spaCy and MiniLM loaded on CPU.
- Latency: each candidate costs two short embedding calls. Long paragraphs with
  many WordNet candidates can take a few seconds on CPU.
- No GPU required; CUDA is opt-in.
