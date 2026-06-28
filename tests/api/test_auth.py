from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from classifier.api.app import create_app
from classifier.api.auth import create_access_token
from classifier.api.settings import Settings


@pytest.fixture()
def auth_client(mini_model_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", mini_model_path)
    monkeypatch.setenv("CLASSIFIER_MODEL_BACKEND", "tfidf")
    monkeypatch.setenv("CLASSIFIER_AUTH_ENABLED", "true")
    monkeypatch.setenv("CLASSIFIER_JWT_SECRET", "test-secret")
    monkeypatch.setenv("CLASSIFIER_DEMO_USERNAME", "demo")
    monkeypatch.setenv("CLASSIFIER_DEMO_PASSWORD", "demo-pass")
    monkeypatch.setenv("CLASSIFIER_LOG_JSON", "false")
    app = create_app(Settings())
    with TestClient(app) as client:
        yield client


def _token(settings: Settings | None = None) -> str:
    settings = settings or Settings(
        auth_enabled=True,
        jwt_secret="test-secret",
        jwt_exp_minutes=60,
        demo_username="demo",
        demo_password="demo-pass",
    )
    token, _ = create_access_token(
        subject=settings.demo_username,
        secret=settings.jwt_secret,
        expires_minutes=settings.jwt_exp_minutes,
    )
    return token


def test_classify_requires_token_when_auth_enabled(auth_client):
    resp = auth_client.post(
        "/v1/classify_document",
        json={"document_text": "The chef simmered tomato sauce with garlic and basil."},
    )
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "UNAUTHORIZED"


def test_classify_with_valid_token(auth_client):
    resp = auth_client.post(
        "/v1/classify_document",
        json={"document_text": "The chef simmered tomato sauce with garlic and basil."},
        headers={"Authorization": f"Bearer {_token()}"},
    )
    assert resp.status_code == 200
    assert resp.json()["label"] == "food"


def test_classify_with_invalid_token(auth_client):
    resp = auth_client.post(
        "/v1/classify_document",
        json={"document_text": "Rocket to orbit."},
        headers={"Authorization": "Bearer not-a-real-token"},
    )
    assert resp.status_code == 401


def test_issue_token_success(auth_client):
    resp = auth_client.post("/auth/token", json={"username": "demo", "password": "demo-pass"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 3600
    assert body["access_token"]


def test_issue_token_rejects_bad_password(auth_client):
    resp = auth_client.post("/auth/token", json={"username": "demo", "password": "wrong"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "UNAUTHORIZED"


def test_issue_token_disabled_when_auth_off(client):
    resp = client.post("/auth/token", json={"username": "demo", "password": "demo"})
    assert resp.status_code == 401
    assert "disabled" in resp.json()["error"]["message"].lower()


def test_health_and_ready_stay_public_with_auth(auth_client):
    assert auth_client.get("/health").status_code == 200
    assert auth_client.get("/ready").status_code == 200


def test_categories_are_public(auth_client):
    resp = auth_client.get("/v1/categories")
    assert resp.status_code == 200
    body = resp.json()
    assert "technology" in body["categories"]
    assert body["out_of_distribution_label"] == "other"


def test_explain_classification(auth_client):
    resp = auth_client.post(
        "/v1/explain_classification",
        json={"document_text": "The rocket reached orbit around Mars.", "top_k": 3},
        headers={"Authorization": f"Bearer {_token()}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "space"
    assert len(body["top_scores"]) == 3
    assert {"max_probability", "margin", "normalized_entropy"} <= body["signals"].keys()


def test_explain_requires_auth(auth_client):
    resp = auth_client.post(
        "/v1/explain_classification",
        json={"document_text": "Rocket to orbit."},
    )
    assert resp.status_code == 401


def test_frontend_root_when_enabled(mini_model_path, monkeypatch, tmp_path):
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>Trellis Demo</body></html>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('ok');", encoding="utf-8")

    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", mini_model_path)
    monkeypatch.setenv("CLASSIFIER_SERVE_FRONTEND", "true")
    monkeypatch.setenv("CLASSIFIER_FRONTEND_DIST", str(dist))
    monkeypatch.setenv("CLASSIFIER_LOG_JSON", "false")

    with TestClient(create_app(Settings())) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Trellis Demo" in resp.text
