from __future__ import annotations

import pytest


@pytest.mark.parametrize("path", ["/classify_document", "/v1/classify_document"])
def test_classify_document_success(client, path):
    # The brief mandates POST /classify_document exactly; /v1 is the versioned alias.
    # Both must resolve to the same handler and return an identical contract.
    resp = client.post(
        path,
        json={"document_text": "The chef simmered tomato sauce with garlic and basil."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "food"
    assert body["message"] == "Classification successful"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["is_ood"] is False
    assert "model_version" in body
    assert "X-Request-ID" in resp.headers


def test_request_id_is_echoed(client):
    resp = client.post(
        "/v1/classify_document",
        json={"document_text": "The striker scored a goal in the match."},
        headers={"X-Request-ID": "fixed-id-123"},
    )
    assert resp.headers["X-Request-ID"] == "fixed-id-123"


def test_classify_batch(client):
    resp = client.post(
        "/v1/classify_batch",
        json={
            "documents": [
                "The rocket reached orbit around Mars.",
                "The team won the football match.",
            ]
        },
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert [r["label"] for r in results] == ["space", "sport"]


def test_batch_matches_single(client):
    # The batched path (predict_many) must produce the same result as per-document predict.
    docs = ["The rocket reached orbit around Mars.", "The chef simmered the tomato sauce."]
    batch = client.post("/classify_batch", json={"documents": docs}).json()["results"]
    singles = [client.post("/classify_document", json={"document_text": d}).json() for d in docs]
    assert [r["label"] for r in batch] == [s["label"] for s in singles]
    assert [round(r["confidence"], 4) for r in batch] == [
        round(s["confidence"], 4) for s in singles
    ]


def test_ood_via_threshold_override(client, monkeypatch):
    # Force a strict threshold so an in-domain doc is rejected, proving the OOD path.
    monkeypatch.setenv("CLASSIFIER_OOD_PROBA_THRESHOLD", "1.01")
    from fastapi.testclient import TestClient

    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    with TestClient(create_app(Settings())) as c:
        resp = c.post("/v1/classify_document", json={"document_text": "Rocket to orbit."})
    assert resp.status_code == 200
    assert resp.json()["label"] == "other"
    assert resp.json()["is_ood"] is True
