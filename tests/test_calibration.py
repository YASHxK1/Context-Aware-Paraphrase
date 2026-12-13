import json
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_calibration_set_covers_general_and_academic_positive_and_negative_pairs():
    rows = json.loads((ROOT / "tests/data/calibration_pairs.json").read_text())
    domains = {row["domain"] for row in rows}
    labels = {row["preserves_meaning"] for row in rows}
    assert {"general", "academic"} <= domains
    assert labels == {True, False}
    assert len(rows) >= 24


def test_calibration_threshold_is_conservative_and_documents_source():
    config = json.loads((ROOT / "synonym_engine/calibration.json").read_text())
    assert config["calibration_dataset"] == "tests/data/calibration_pairs.json"
    assert config["minimum_precision_target"] >= 0.9
    assert config["minimum_similarity"] > 0.5
