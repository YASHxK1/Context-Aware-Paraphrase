from functools import lru_cache
from pathlib import Path
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .engine import SynonymEngine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        engine = get_engine()
    except RuntimeError:
        logger.exception("Synonym engine startup failed while loading semantic model.")
        raise
    app.state.engine = engine
    logger.info(
        "Synonym engine ready: model=%s, device=%s, embeddings_loaded=%s",
        engine.ranker.model_name,
        engine.ranker.device,
        engine.ranker.embeddings_loaded,
    )
    yield


app = FastAPI(
    title="Context-Aware Synonym Engine",
    version="0.1.0",
    lifespan=lifespan,
)
UI_FILE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(UI_FILE)


@app.get("/health")
def health():
    engine = getattr(app.state, "engine", None)
    return {
        "status": "ok" if engine is not None else "starting",
        "model": engine.ranker.model_name if engine else None,
        "device": engine.ranker.device if engine else None,
        "embeddings_loaded": engine.ranker.embeddings_loaded if engine else False,
    }


class SuggestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    apply_replacements: bool = False
    # Optional per-request overrides of the calibrated gates.
    sentence_threshold: float | None = Field(default=None, ge=0.50, le=1.0)
    word_threshold: float | None = Field(default=None, ge=0.0, le=0.95)


@app.get("/config")
def config():
    engine = getattr(app.state, "engine", None) or get_engine()
    return {
        "model": engine.ranker.model_name,
        "device": engine.ranker.device,
        "embeddings_loaded": engine.ranker.embeddings_loaded,
        "sentence_threshold": float(engine.ranker.thresholds["minimum_similarity"]),
        "word_threshold": float(engine.ranker.thresholds["minimum_word_similarity"]),
        "apply_threshold": float(engine.ranker.similarity_threshold),
    }


@lru_cache
def get_engine() -> SynonymEngine:
    return SynonymEngine()


@app.post("/suggest")
def suggest(request: SuggestRequest):
    try:
        engine = getattr(app.state, "engine", None) or get_engine()
        return engine.suggest(
            request.text,
            request.apply_replacements,
            sentence_threshold=request.sentence_threshold,
            word_threshold=request.word_threshold,
        ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
