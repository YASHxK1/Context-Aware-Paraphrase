from dataclasses import dataclass
from typing import Any

import spacy


ELIGIBLE_POS = {"NOUN", "VERB", "ADJ", "ADV"}


@dataclass(frozen=True)
class AnalyzedToken:
    text: str
    lemma: str
    pos: str
    tag: str
    start: int
    end: int
    sentence: str
    sentence_start: int
    sentence_end: int
    is_stop: bool
    is_entity: bool
    is_alpha: bool


class TextProcessor:
    """spaCy-backed document parser. Original offsets are retained for safe edits."""

    def __init__(self, model: str = "en_core_web_sm", nlp: Any | None = None):
        if nlp is None:
            try:
                nlp = spacy.load(model)
            except OSError as exc:
                raise RuntimeError(
                    f"spaCy model {model!r} is missing. Install it with: "
                    f"python -m spacy download {model}"
                ) from exc
        self.nlp = nlp

    def analyze(self, text: str) -> list[AnalyzedToken]:
        doc = self.nlp(text)
        result = []
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            sent = token.sent
            result.append(
                AnalyzedToken(
                    text=token.text,
                    lemma=token.lemma_.lower() or token.text.lower(),
                    pos=token.pos_,
                    tag=token.tag_,
                    start=token.idx,
                    end=token.idx + len(token),
                    sentence=sent.text,
                    sentence_start=sent.start_char,
                    sentence_end=sent.end_char,
                    is_stop=token.is_stop,
                    is_entity=token.ent_type_ != "",
                    is_alpha=token.is_alpha,
                )
            )
        return result

    def sentences(self, text: str) -> list[str]:
        return [s.text for s in self.nlp(text).sents]
