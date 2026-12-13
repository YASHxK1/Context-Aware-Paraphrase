from types import SimpleNamespace

from synonym_engine.engine import SynonymEngine
from synonym_engine.importance import ImportanceScorer
from synonym_engine.models import Replacement
from synonym_engine.processing import TextProcessor
from synonym_engine.ranking import CandidateRanker
from synonym_engine.verification import VerificationEngine


class FakeProcessor:
    def analyze(self, text):
        return [
            SimpleNamespace(
                text="quick", lemma="quick", pos="ADJ", tag="JJ", start=2, end=7,
                sentence="A quick fox jumps.", sentence_start=0, sentence_end=len(text),
                is_stop=False, is_entity=False, is_alpha=True,
            )
        ]


class FakeRetriever:
    def retrieve(self, lemma, pos, context):
        return ["rapid", "fast"]


class FakeRanker:
    def rank(self, original, candidate, pos, tag, context, technical=False):
        from synonym_engine.models import CandidateSuggestion

        score = 0.9 if candidate == "fast" else 0.4
        return CandidateSuggestion(
            original, candidate, context, score, score, 1, score, 1, 0,
            reasons=[], accepted=score > 0.8,
        )


def test_suggestion_keeps_original_by_default():
    text = "A quick fox jumps."
    result = SynonymEngine(FakeProcessor(), FakeRetriever(), FakeRanker()).suggest(text)
    assert result.original_text == result.transformed_text == text
    assert len(result.suggestions) == 2
    assert result.review_recommended is False
    assert result.application_status == "disabled"


def test_apply_replacement_preserves_unmodified_text():
    text = "A quick fox jumps."
    result = SynonymEngine(
        FakeProcessor(), FakeRetriever(), FakeRanker(), apply_threshold=0.8
    ).suggest(text, apply_replacements=True)
    assert result.transformed_text == "A fast fox jumps."
    assert result.replacements[0].start == 2
    assert result.review_recommended
    assert result.application_status == "applied"


def test_no_candidates_status():
    class EmptyRetriever:
        def retrieve(self, lemma, pos, context):
            return []

    result = SynonymEngine(FakeProcessor(), EmptyRetriever(), FakeRanker()).suggest(
        "A quick fox jumps.", apply_replacements=True
    )
    assert result.application_status == "no_candidates"
    assert result.suggestions == []


def test_candidates_rejected_by_confidence_status():
    class RejectingRanker(FakeRanker):
        def rank(self, original, candidate, pos, tag, context, technical=False):
            item = super().rank(original, candidate, pos, tag, context, technical)
            from dataclasses import replace

            return replace(item, accepted=False)

    result = SynonymEngine(
        FakeProcessor(), FakeRetriever(), RejectingRanker()
    ).suggest("A quick fox jumps.", apply_replacements=True)
    assert result.suggestions
    assert not result.replacements
    assert result.application_status == "rejected"


def test_importance_filters_entities_and_technical_words():
    scorer = ImportanceScorer()
    basic = dict(text="API", lemma="api", pos="NOUN", tag="NN", start=0, end=3,
                 sentence="API works.", sentence_start=0, sentence_end=10,
                 is_stop=False, is_entity=False, is_alpha=True)
    assert not scorer.eligible(SimpleNamespace(**basic))
    basic.update(text="Acme", lemma="acme", pos="NOUN", is_entity=True)
    assert not scorer.eligible(SimpleNamespace(**basic))


def test_verification_flags_changed_numeric_claim():
    result = VerificationEngine().verify(
        "The value is 10%.", "The value is 12%.",
        [Replacement(12, 15, "10%", "12%", 0.9)],
    )
    assert not result["factual_claims_preserved"]


def test_no_embedding_fallback_never_accepts_automatic_replacement():
    ranker = CandidateRanker(load_embeddings=False)
    candidate = ranker.rank(
        "quiet", "silent", "ADJ", "JJ", "The room was quiet.", technical=False
    )
    assert not candidate.accepted
    assert any("fallback suggestions are never auto-applied" in r for r in candidate.reasons)


def test_inflected_form_is_not_auto_applied():
    ranker = CandidateRanker()
    candidate = ranker.rank(
        "transforming", "translate", "VERB", "VBG",
        "The company is transforming its operations.", technical=False,
    )
    assert not candidate.accepted
    assert any("inflected form" in reason for reason in candidate.reasons)


def test_custom_thresholds_override_the_calibrated_gates():
    ranker = CandidateRanker()
    sentence = "The company reported an enormous increase in revenue."
    default = ranker.rank("enormous", "tremendous", "ADJ", "JJ", sentence)
    assert default.accepted

    stricter_sentence = ranker.rank(
        "enormous", "tremendous", "ADJ", "JJ", sentence, sentence_floor=1.0
    )
    assert not stricter_sentence.accepted

    stricter_word = ranker.rank(
        "enormous", "tremendous", "ADJ", "JJ", sentence, word_floor=0.95
    )
    assert not stricter_word.accepted


def test_engine_rejects_out_of_range_thresholds():
    import pytest

    with pytest.raises(ValueError):
        SynonymEngine(FakeProcessor(), FakeRetriever(), FakeRanker()).suggest(
            "A quick fox jumps.", sentence_threshold=0.2
        )
    with pytest.raises(ValueError):
        SynonymEngine(FakeProcessor(), FakeRetriever(), FakeRanker()).suggest(
            "A quick fox jumps.", word_threshold=0.99
        )


def test_embedding_model_load_is_explicit_and_cpu_by_default(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    class StubModel:
        def __init__(self, model_name, device):
            self.model_name = model_name
            self.device = device

        def encode(self, texts, **kwargs):
            import numpy as np

            return np.tile([1.0, 0.0], (len(texts), 1))

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=StubModel),
    )
    torch_stub = ModuleType("torch")
    torch_stub.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    ranker = CandidateRanker(load_embeddings=False)
    ranker.enable_embeddings()
    assert ranker.embeddings_loaded
    assert ranker.device == "cpu"
