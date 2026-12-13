import re

from .models import Replacement


class VerificationEngine:
    def verify(self, original: str, transformed: str, replacements: list[Replacement]) -> dict:
        changes = [r for r in replacements if r.original.lower() != r.replacement.lower()]
        factual_terms = re.compile(r"\b\d+(?:\.\d+)?%?\b")
        facts_preserved = factual_terms.findall(original) == factual_terms.findall(transformed)
        return {
            "meaning_preservation": "needs_review" if changes else "unchanged",
            "grammar_check": "not_automated",
            "awkwardness_check": "not_automated",
            "factual_claims_preserved": facts_preserved,
            "changed_replacements": len(changes),
            "warnings": (
                ["Numeric claims changed; human review required."]
                if not facts_preserved
                else (["Automated similarity is not proof of meaning preservation."] if changes else [])
            ),
        }
