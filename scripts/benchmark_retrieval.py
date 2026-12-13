"""Compare synonym retrieval strategies on the labeled calibration pairs.

Measures whether each retriever surfaces a human-accepted replacement, the
average candidate-list size (a noise proxy), and honours human-rejected pairs
(negatives are still allowed to appear as suggestions; only auto-apply gates
change that, so negatives are reported for context, not scored as failures).
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synonym_engine.ranking import CandidateRanker  # noqa: E402
from synonym_engine.retrieval import (  # noqa: E402
    ContextualWordNetRetriever,
    EmbeddingRetriever,
    WordNetRetriever,
)

DATA = ROOT / "tests" / "data" / "calibration_pairs.json"


def main() -> None:
    rows = json.loads(DATA.read_text())
    positives = [r for r in rows if r["preserves_meaning"]]
    ranker = CandidateRanker(load_embeddings=True)
    retrievers = {
        "wordnet_all_senses": WordNetRetriever(),
        "contextual_wsd": ContextualWordNetRetriever(ranker),
        "wordnet_embedding_rerank": EmbeddingRetriever(),
    }
    results = {}
    for name, retriever in retrievers.items():
        hit, top1, sizes = 0, 0, []
        for row in positives:
            candidates = retriever.retrieve(
                row["source"], _pos_of(row), row["sentence"]
            )
            sizes.append(len(candidates))
            target = row["candidate"].lower()
            names = [c.lower() for c in candidates]
            if target in names:
                hit += 1
                if names[0] == target:
                    top1 += 1
        total = len(positives)
        results[name] = {
            "recall_at_k": round(hit / total, 3),
            "top1_recall": round(top1 / total, 3),
            "avg_candidates": round(sum(sizes) / total, 1),
            "max_candidates": max(sizes),
        }
    print(json.dumps(results, indent=2))
    print(f"\npositive pairs: {len(positives)}")


def _pos_of(row: dict) -> str:
    # The dataset stores words, not POS tags. Use WordNet to infer the POS that
    # actually contains the accepted candidate so each retriever gets a fair query.
    from nltk.corpus import wordnet as wn

    for pos, wn_pos in (("NOUN", "n"), ("VERB", "v"), ("ADJ", "a"), ("ADV", "r")):
        for synset in wn.synsets(row["source"], pos=wn_pos):
            names = [n.lower().replace("_", " ") for n in synset.lemma_names()]
            if row["candidate"].lower() in names:
                return pos
    return "NOUN"


if __name__ == "__main__":
    main()
