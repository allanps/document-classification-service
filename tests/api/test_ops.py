from __future__ import annotations


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_reports_loaded_model(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ready"
    assert body["backend"] == "tfidf"
    assert body["model_version"].startswith("tfidf-logreg")


def test_metrics_exposed(client):
    # Generate one request so a counter is populated.
    client.post("/v1/classify_document", json={"document_text": "Rocket to Mars orbit."})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "classifier_requests_total" in resp.text
    assert "classifier_predictions_total" in resp.text


def test_openapi_available(client):
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    paths = resp.json()["paths"]
    # Both the brief's canonical path and the versioned alias are advertised.
    assert "/classify_document" in paths
    assert "/v1/classify_document" in paths
    # Error statuses advertise the envelope the handlers actually emit, not
    # FastAPI's default validation shape.
    responses = paths["/classify_document"]["post"]["responses"]
    for status in ("422", "413", "503", "500"):
        ref = responses[status]["content"]["application/json"]["schema"]["$ref"]
        assert ref == "#/components/schemas/ErrorResponse"


def test_ready_not_ready_when_model_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(tmp_path / "does-not-exist.joblib"))
    from fastapi.testclient import TestClient

    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    with TestClient(create_app(Settings())) as c:
        assert c.get("/health").status_code == 200  # liveness still ok
        ready = c.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["model_loaded"] is False
        clf = c.post("/v1/classify_document", json={"document_text": "anything"})
        assert clf.status_code == 503
        assert clf.json()["error"]["code"] == "MODEL_NOT_LOADED"
