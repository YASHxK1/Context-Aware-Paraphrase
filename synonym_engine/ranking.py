import re
from difflib import SequenceMatcher
from pathlib import Path
import json
import logging
import os

from .models import CandidateSuggestion

logger = logging.getLogger(__name__)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CALIBRATION_FILE = Path(__file__).parent / "calibration.json"


class CandidateRanker:
    def __init__(
        self,
        similarity_threshold: float | None = None,
        *,
        load_embeddings: bool = True,
        device: str | None = None,
    ):
        self._model = None
        self.device = device or os.getenv("SYNONYM_DEVICE", "cpu").lower()
        self.model_name = MODEL_NAME
        self.thresholds = self._load_thresholds()
        calibrated = float(self.thresholds["apply_threshold"])
        self.similarity_threshold = (
            calibrated if similarity_threshold is None else similarity_threshold
        )
        self.fallback_threshold = float(self.thresholds["fallback_threshold"])
        if load_embeddings:
            self.enable_embeddings(device=self.device)

    @staticmethod
    def _load_thresholds() -> dict:
        try:
            return json.loads(CALIBRATION_FILE.read_text())
        except (OSError, ValueError):
            logger.warning("Calibration file missing; using conservative built-in thresholds.")
            return {"apply_threshold": 0.82, "fallback_threshold": 0.99}

    def _similarity(self, source: str, candidate: str, context: str) -> float:
        if self._model is not None:
            changed = re.sub(r"\b" + re.escape(source) + r"\b", candidate, context, count=1, flags=re.I)
            vectors = self._model.encode(
                [context, changed], normalize_embeddings=True, convert_to_numpy=True
            )
            return max(0.0, float(vectors[0] @ vectors[1]))
        # Conservative lexical fallback; deliberately scores low for unrelated forms.
        return SequenceMatcher(None, source.lower(), candidate.lower()).ratio() * 0.45

    @property
    def embeddings_loaded(self) -> bool:
        return self._model is not None

    def embed_texts(self, texts: list[str]):
        if self._model is None:
            raise RuntimeError("Embeddings are not loaded.")
        return self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )

    def text_similarity(self, first: str, second: str) -> float:
        vectors = self.embed_texts([first, second])
        return max(0.0, float(vectors[0] @ vectors[1]))

    def enable_embeddings(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
    ):
        selected_device = (device or self.device).lower()
        if selected_device not in {"cpu", "cuda"}:
            raise ValueError("SYNONYM_DEVICE must be either 'cpu' or 'cuda'.")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Sentence Transformers is required for the default engine. "
                "Install CPU dependencies with `pip install torch "
                "--index-url https://download.pytorch.org/whl/cpu`, then run "
                "`pip install -e '.[test,embeddings]'`."
            ) from exc
        if selected_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "SYNONYM_DEVICE=cuda was requested, but CUDA is unavailable. "
                "Install a CUDA-enabled PyTorch build or use SYNONYM_DEVICE=cpu."
            )
        logger.info("Loading semantic model %s on %s.", model_name, selected_device)
        try:
            self._model = SentenceTransformer(model_name, device=selected_device)
            # Force a small inference now so startup confirms usable model weights.
            self._model.encode(["model startup check"], convert_to_numpy=True)
        except Exception as exc:
            self._model = None
            raise RuntimeError(
                f"Could not load Sentence Transformers model {model_name!r} on "
                f"{selected_device}: {exc}"
            ) from exc
        self.model_name = model_name
        self.device = selected_device
        logger.info("Semantic model ready: %s (device=%s).", model_name, selected_device)

    def rank(
        self,
        original: str,
        candidate: str,
        pos: str,
        tag: str,
        context: str,
        technical: bool = False,
        sentence_floor: float | None = None,
        word_floor: float | None = None,
    ) -> CandidateSuggestion:
        similarity = self._similarity(original, candidate, context)
        lexical = (
            self.text_similarity(original, candidate)
            if self.embeddings_loaded
            else 0.0
        )
        required_sentence = (
            float(self.thresholds["minimum_similarity"])
            if sentence_floor is None
            else float(sentence_floor)
        )
        required_word = (
            float(self.thresholds.get("minimum_word_similarity", 0.55))
            if word_floor is None
            else float(word_floor)
        )
        compatible = float(candidate.replace(" ", "").isalpha())
        # Preserve simple inflections where feasible; don't silently edit multiword forms.
        inflection_ok = not (tag in {"NNS", "VBD", "VBG", "VBN", "VBZ", "JJR", "JJS"})
        grammar = compatible * (1.0 if inflection_ok else 0.55)
        contextual = similarity
        readability = 1.0 if len(candidate.split()) <= 2 else 0.5
        technical_risk = 0.0 if not technical else 1.0
        # Semantic preservation dominates. Grammar/readability are modest
        # modifiers, never substitutes for contextual meaning compatibility.
        score = 0.85 * similarity + 0.10 * grammar + 0.05 * readability - 0.50 * technical_risk
        threshold = self.similarity_threshold if self.embeddings_loaded else self.fallback_threshold
        if self.embeddings_loaded and sentence_floor is not None:
            # Keep the score gate aligned with the sentence gate using the same
            # weights used during calibration.
            threshold = 0.85 * required_sentence + 0.15
        # Literal substitution must keep the original inflection; otherwise the
        # sentence becomes ungrammatical (e.g. "is transforming" -> "is translate").
        accepted = (
            self.embeddings_loaded
            and score >= threshold
            and similarity >= required_sentence
            and lexical >= required_word
            and compatible > 0
            and technical_risk == 0
            and inflection_ok
        )
        reasons = [
            f"semantic/context similarity: {similarity:.2f}",
            f"word-level semantic similarity: {lexical:.2f}",
            "POS-compatible lexical candidate" if compatible else "candidate form is not lexical",
        ]
        if not inflection_ok:
            reasons.append("inflection may need adjustment")
        if technical_risk:
            reasons.append("technical meaning may change")
        if not self.embeddings_loaded:
            reasons.append("embedding model unavailable; fallback suggestions are never auto-applied")
        if not accepted:
            if self.embeddings_loaded and not inflection_ok:
                reasons.append("inflected form; substitution would break grammar")
            elif self.embeddings_loaded and lexical < required_word:
                reasons.append("word-level semantic similarity below safe floor")
            else:
                reasons.append(f"below calibrated confidence threshold ({threshold:.2f})")
        return CandidateSuggestion(
            original=original,
            candidate=candidate,
            sentence=context,
            score=round(score, 4),
            semantic_similarity=round(similarity, 4),
            grammatical_compatibility=round(grammar, 4),
            contextual_relevance=round(contextual, 4),
            readability=readability,
            technical_risk=technical_risk,
            reasons=reasons,
            accepted=accepted,
            lexical_similarity=round(lexical, 4),
        )
