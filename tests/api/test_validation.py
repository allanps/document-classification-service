from __future__ import annotations


def test_missing_field_returns_422(client):
    resp = client.post("/v1/classify_document", json={})
    assert resp.status_code == 422
    err = resp.json()["error"]
    assert err["code"] == "VALIDATION_ERROR"
    assert "request_id" in err


def test_empty_text_returns_422(client):
    resp = client.post("/v1/classify_document", json={"document_text": "   "})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_oversized_text_returns_413(client):
    # Body under the Content-Length guard but text over the per-document byte limit.
    big = "word " * 1000  # ~5000 bytes, limit is 2000 in the fixture
    resp = client.post("/v1/classify_document", json={"document_text": big})
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_wrong_type_returns_422(client):
    resp = client.post("/v1/classify_document", json={"document_text": 12345})
    assert resp.status_code == 422


def test_batch_blank_item_returns_422(client):
    resp = client.post("/v1/classify_batch", json={"documents": ["ok text", "  "]})
    assert resp.status_code == 422


def test_error_envelope_shape(client):
    resp = client.post("/v1/classify_document", json={})
    body = resp.json()
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) == {"code", "message", "request_id"}
