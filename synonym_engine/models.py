from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CandidateSuggestion:
    original: str
    candidate: str
    sentence: str
    score: float
    semantic_similarity: float
    grammatical_compatibility: float
    contextual_relevance: float
    readability: float
    technical_risk: float
    reasons: list[str] = field(default_factory=list)
    accepted: bool = False
    lexical_similarity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Replacement:
    start: int
    end: int
    original: str
    replacement: str
    score: float


@dataclass
class SuggestionResult:
    original_text: str
    transformed_text: str
    suggestions: list[CandidateSuggestion]
    replacements: list[Replacement]
    verification: dict[str, Any]
    review_recommended: bool = False
    application_status: str = "disabled"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "transformed_text": self.transformed_text,
            "suggestions": [item.to_dict() for item in self.suggestions],
            "replacements": [asdict(item) for item in self.replacements],
            "verification": self.verification,
            "review_recommended": self.review_recommended,
            "application_status": self.application_status,
        }
