from fastapi.testclient import TestClient

from synonym_engine.api import app


def test_frontend_is_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "Find the right" in response.text
    for state in ("disabled", "no_candidates", "rejected", "applied"):
        assert f"{state}:" in response.text


def test_health_reports_loaded_model_after_startup():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["embeddings_loaded"] is True
    assert response.json()["device"] == "cpu"


def test_config_exposes_calibrated_thresholds():
    with TestClient(app) as client:
        response = client.get("/config")
    body = response.json()
    assert response.status_code == 200
    assert body["sentence_threshold"] == 0.9668
    assert body["word_threshold"] == 0.6521
    assert body["apply_threshold"] == 0.9718


def test_suggest_accepts_threshold_overrides_and_rejects_out_of_range():
    with TestClient(app) as client:
        ok = client.post(
            "/suggest",
            json={
                "text": "The company reported an enormous increase in revenue.",
                "apply_replacements": True,
                "sentence_threshold": 1.0,
                "word_threshold": 0.95,
            },
        )
        invalid = client.post(
            "/suggest",
            json={"text": "A short sentence.", "sentence_threshold": 0.1},
        )
    assert ok.status_code == 200
    assert ok.json()["application_status"] == "rejected"
    assert invalid.status_code == 422
