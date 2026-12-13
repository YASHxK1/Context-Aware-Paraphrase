from abc import ABC, abstractmethod


POS_TO_WORDNET = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}


class SynonymRetriever(ABC):
    @abstractmethod
    def retrieve(self, lemma: str, pos: str, context: str) -> list[str]:
        raise NotImplementedError


class WordNetRetriever(SynonymRetriever):
    """WordNet baseline; candidates are deliberately not treated as interchangeable."""

    def __init__(self):
        from nltk.corpus import wordnet

        self.wordnet = wordnet

    def retrieve(self, lemma: str, pos: str, context: str) -> list[str]:
        wn_pos = POS_TO_WORDNET.get(pos)
        if not wn_pos:
            return []
        candidates = set()
        try:
            for synset in self.wordnet.synsets(lemma, pos=wn_pos):
                for item in synset.lemmas():
                    name = item.name().replace("_", " ")
                    if name.lower() != lemma.lower() and name.isalpha():
                        candidates.add(name)
        except LookupError:
            return []
        return sorted(candidates)


class ContextualWordNetRetriever(SynonymRetriever):
    """WordNet retrieval with embedding-based word-sense disambiguation.

    For a lemma, each WordNet synset is described by its definition and
    examples. The synset whose description best matches the sentence is used,
    so a candidate is only returned if it belongs to the intended sense.
    """

    def __init__(self, embedder, sense_margin: float = 0.20):
        self.embedder = embedder
        self.sense_margin = sense_margin
        self.wordnet = WordNetRetriever().wordnet

    def _synset_text(self, synset) -> str:
        examples = " ".join(synset.examples()[:2])
        return f"{synset.definition()} {examples}".strip()

    def retrieve(self, lemma: str, pos: str, context: str) -> list[str]:
        wn_pos = POS_TO_WORDNET.get(pos)
        if not wn_pos:
            return []
        try:
            synsets = self.wordnet.synsets(lemma, pos=wn_pos)[:8]
        except LookupError:
            return []
        if not synsets:
            return []
        descriptions = [self._synset_text(s) for s in synsets]
        vectors = self.embedder.embed_texts([context, *descriptions])
        scores = [float(vectors[0] @ v) for v in vectors[1:]]
        # Conservative WSD: default to the most frequent (first) sense unless a
        # later sense matches the context decisively better. Small embedding
        # margins are unreliable, so a wide margin avoids rare-sense mistakes.
        selected = [synsets[0]]
        selected.extend(
            synset
            for synset, score in zip(synsets[1:], scores[1:])
            if score - scores[0] >= self.sense_margin
        )
        antonyms = set()
        for synset in selected:
            for item in synset.lemmas():
                antonyms.update(
                    antonym.name().replace("_", " ").lower()
                    for antonym in item.antonyms()
                )
        candidates = set()
        for synset in selected:
            for item in synset.lemmas():
                name = item.name().replace("_", " ")
                if (
                    name.lower() != lemma.lower()
                    and name.isalpha()
                    and name[0].islower()
                    and name.lower() not in antonyms
                ):
                    candidates.add(name)
        return sorted(candidates)


class EmbeddingRetriever(SynonymRetriever):
    """Optional static embedding neighbor retrieval; model loads only when requested."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the optional dependency with: pip install -e '.[embeddings]'"
            ) from exc
        self.model = SentenceTransformer(model_name, device="cpu")
        self.lexical = WordNetRetriever()

    def retrieve(self, lemma: str, pos: str, context: str) -> list[str]:
        # WordNet provides a bounded lexical candidate vocabulary; contextual
        # sentence embeddings select candidates that best preserve this sentence.
        candidates = self.lexical.retrieve(lemma, pos, context)
        if not candidates:
            return []
        original = context.replace(lemma, " " + lemma + " ", 1)
        variants = [context.replace(lemma, candidate, 1) for candidate in candidates]
        vectors = self.model.encode([original, *variants], normalize_embeddings=True)
        ranked = sorted(
            zip(candidates, vectors[1:]),
            key=lambda item: float(vectors[0] @ item[1]),
            reverse=True,
        )
        return [candidate for candidate, _ in ranked]
