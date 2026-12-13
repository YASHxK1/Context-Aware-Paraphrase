from sklearn.feature_extraction.text import TfidfVectorizer

from .processing import AnalyzedToken, ELIGIBLE_POS


TECHNICAL_MARKERS = {
    "api", "http", "json", "sql", "python", "javascript", "cpu", "gpu",
    "model", "database", "endpoint", "protocol", "algorithm", "dataset",
    "parameter", "function", "class", "token", "embedding",
}


class ImportanceScorer:
    """Prioritize informative content words; technical markers are conservatively excluded."""

    def __init__(self, max_features: int = 4000):
        self.max_features = max_features

    def scores(self, text: str, tokens: list[AnalyzedToken]) -> dict[tuple[int, int], float]:
        eligible = [t for t in tokens if t.is_alpha and not t.is_stop]
        words = [t.lemma for t in eligible]
        if not words:
            return {}
        try:
            vectorizer = TfidfVectorizer(
                max_features=self.max_features, token_pattern=r"(?u)\b\w+\b"
            )
            matrix = vectorizer.fit_transform([" ".join(words)])
            weights = dict(zip(vectorizer.get_feature_names_out(), matrix.toarray()[0]))
            return {
                (t.start, t.end): float(weights.get(t.lemma, 0.0))
                for t in eligible
            }
        except ValueError:
            return {}

    def eligible(self, token: AnalyzedToken) -> bool:
        lemma = token.lemma.lower()
        return (
            token.pos in ELIGIBLE_POS
            and token.is_alpha
            and not token.is_stop
            and not token.is_entity
            and lemma not in TECHNICAL_MARKERS
            and len(lemma) > 2
        )
