"""Context-aware, explainable synonym suggestions."""

from .engine import SynonymEngine
from .models import CandidateSuggestion, Replacement, SuggestionResult

__all__ = ["SynonymEngine", "CandidateSuggestion", "Replacement", "SuggestionResult"]
