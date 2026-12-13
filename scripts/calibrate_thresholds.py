"""Calibrate semantic cutoffs from the labeled replacement-pair dataset."""
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synonym_engine.ranking import CandidateRanker, MODEL_NAME  # noqa: E402

DATA = ROOT / "tests" / "data" / "calibration_pairs.json"
OUTPUT = ROOT / "synonym_engine" / "calibration.json"
PRECISION_TARGET = 0.90


def main() -> None:
    ranker = CandidateRanker(load_embeddings=True)
    rows = json.loads(DATA.read_text())
    scored = []
    word_sims = []
    for row in rows:
        sim = ranker._similarity(
            row["source"], row["candidate"], row["sentence"]
        )
        word_sim = ranker.text_similarity(row["source"], row["candidate"])
        scored.append(
            (sim, bool(row["preserves_meaning"]), row["domain"])
        )
        word_sims.append((word_sim, bool(row["preserves_meaning"])))

    candidates = sorted({score for score, _, _ in scored}, reverse=True)
    domains = {domain for _, _, domain in scored}
    viable = []
    for threshold in candidates:
        selected = [
            (label, domain)
            for score, label, domain in scored
            if score >= threshold
        ]
        if not selected:
            continue
        domain_precisions = {}
        for domain in domains:
            domain_selected = [
                label for label, group in selected if group == domain
            ]
            if not domain_selected:
                break
            domain_precisions[domain] = sum(domain_selected) / len(domain_selected)
        if len(domain_precisions) != len(domains):
            continue
        if all(value >= PRECISION_TARGET for value in domain_precisions.values()):
            precision = sum(label for label, _ in selected) / len(selected)
            recall = sum(label for label, _ in selected)
            recall /= sum(label for _, label, _ in scored)
            viable.append(
                (recall, threshold, precision, len(selected), domain_precisions)
            )
    if not viable:
        raise SystemExit(
            "No threshold meets the 90% precision target; inspect labels/model "
            "rather than weakening the target."
        )
    recall, min_similarity, precision, accepted, domain_precisions = max(viable)
    # The word-level floor is the weakest human-accepted synonym, so no
    # auto-edit may be less semantically close than any labeled good pair.
    positive_word_sims = sorted(
        score for score, label in word_sims if label
    )
    negative_word_sims = sorted(
        score for score, label in word_sims if not label
    )
    # The word-level floor is the median similarity of human-accepted pairs:
    # auto-edits must be at least as lexically close as a typical good synonym.
    # A minimum-of-positives floor was too loose to reject unrelated senses.
    minimum_word_similarity = statistics.median(positive_word_sims)
    # Align the separate score cutoff with the minimum allowed semantic cosine
    # under the documented base weights (semantic .85, grammar .10, readability .05).
    apply_threshold = round(0.85 * min_similarity + 0.15, 4)
    result = {
        "model": MODEL_NAME,
        "calibration_dataset": "tests/data/calibration_pairs.json",
        "minimum_similarity": round(min_similarity, 4),
        "minimum_word_similarity": round(minimum_word_similarity, 4),
        "apply_threshold": apply_threshold,
        "fallback_threshold": 0.99,
        "minimum_precision_target": PRECISION_TARGET,
        "calibration_examples": len(scored),
        "accepted_examples": accepted,
        "precision": round(precision, 4),
        "precision_by_domain": {
            domain: round(value, 4)
            for domain, value in domain_precisions.items()
        },
        "recall": round(recall, 4),
        "word_similarity_range_positives": [
            round(positive_word_sims[0], 4),
            round(positive_word_sims[-1], 4),
        ],
        "word_floor_rule": "median of human-accepted word-level similarities",
        "word_similarity_range_negatives": [
            round(negative_word_sims[0], 4),
            round(negative_word_sims[-1], 4),
        ],
        "notes": "Labeled-pair calibration; validate with independent human review before production use.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
