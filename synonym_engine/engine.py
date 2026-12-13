import inspect

from .importance import ImportanceScorer
from .models import Replacement, SuggestionResult
from .processing import TextProcessor
from .ranking import CandidateRanker
from .retrieval import ContextualWordNetRetriever, SynonymRetriever, WordNetRetriever
from .verification import VerificationEngine


class SynonymEngine:
    def __init__(
        self,
        processor: TextProcessor | None = None,
        retriever: SynonymRetriever | None = None,
        ranker: CandidateRanker | None = None,
        *,
        max_suggestions_per_token: int = 3,
        apply_threshold: float | None = None,
    ):
        self.processor = processor or TextProcessor()
        self.ranker = ranker or CandidateRanker()
        if retriever is not None:
            self.retriever = retriever
        elif getattr(self.ranker, "embeddings_loaded", False):
            self.retriever = ContextualWordNetRetriever(self.ranker)
        else:
            self.retriever = WordNetRetriever()
        self.importance = ImportanceScorer()
        self.verifier = VerificationEngine()
        self.max_suggestions_per_token = max_suggestions_per_token
        self.apply_threshold = (
            getattr(self.ranker, "similarity_threshold", 0.82)
            if apply_threshold is None
            else apply_threshold
        )

    def suggest(
        self,
        text: str,
        apply_replacements: bool = False,
        *,
        sentence_threshold: float | None = None,
        word_threshold: float | None = None,
    ) -> SuggestionResult:
        for name, value, low, high in (
            ("sentence_threshold", sentence_threshold, 0.50, 1.0),
            ("word_threshold", word_threshold, 0.0, 0.95),
        ):
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
        ranker_supports_floors = (
            "sentence_floor"
            in inspect.signature(self.ranker.rank).parameters
        )
        apply_gate = (
            self.apply_threshold
            if sentence_threshold is None
            else 0.85 * sentence_threshold + 0.15
        )
        tokens = self.processor.analyze(text)
        token_scores = self.importance.scores(text, tokens)
        suggestions = []
        replacements = []
        seen = set()
        for token in tokens:
            if not self.importance.eligible(token) or (token.start, token.end) in seen:
                continue
            # Filter only terms with no measurable document salience. In a
            # single-document TF-IDF corpus, IDF is constant across terms.
            if token_scores.get((token.start, token.end), 0.0) <= 0:
                continue
            seen.add((token.start, token.end))
            candidates = self.retriever.retrieve(token.lemma, token.pos, token.sentence)
            floors = (
                {"sentence_floor": sentence_threshold, "word_floor": word_threshold}
                if ranker_supports_floors
                else {}
            )
            ranked = [
                self.ranker.rank(
                    token.text, candidate, token.pos, token.tag, token.sentence,
                    technical=False, **floors,
                )
                for candidate in candidates
            ]
            ranked.sort(key=lambda item: item.score, reverse=True)
            suggestions.extend(ranked[: self.max_suggestions_per_token])
            if apply_replacements and ranked and ranked[0].accepted and ranked[0].score >= apply_gate:
                replacement_text = ranked[0].candidate
                if token.text[:1].isupper():
                    replacement_text = replacement_text[:1].upper() + replacement_text[1:]
                replacements.append(
                    Replacement(token.start, token.end, token.text, replacement_text, ranked[0].score)
                )
        transformed = text
        for replacement in sorted(replacements, key=lambda r: r.start, reverse=True):
            transformed = transformed[: replacement.start] + replacement.replacement + transformed[replacement.end :]
        verification = self.verifier.verify(text, transformed, replacements)
        if not apply_replacements:
            application_status = "disabled"
        elif not suggestions:
            application_status = "no_candidates"
        elif replacements:
            application_status = "applied"
        else:
            application_status = "rejected"
        return SuggestionResult(
            original_text=text,
            transformed_text=transformed,
            suggestions=suggestions,
            replacements=replacements,
            verification=verification,
            review_recommended=bool(replacements) or not verification["factual_claims_preserved"],
            application_status=application_status,
        )
