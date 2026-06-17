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
    # Body under the whole-request cap but text over the per-document byte limit, so this
    # exercises the route-level guard, not the Content-Length middleware.
    big = "word " * 1000  # ~5000 bytes, document limit is 2000 in the fixture
    resp = client.post("/v1/classify_document", json={"document_text": big})
    assert resp.status_code == 413
    err = resp.json()["error"]
    assert err["code"] == "PAYLOAD_TOO_LARGE"
    assert "document_text" in err["message"]


def test_oversized_request_body_returns_413(mini_model_path, monkeypatch):
    # Body over the whole-request cap: the Content-Length middleware rejects it before
    # parsing, so even a tiny document_text inside an oversized body never reaches the route.
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", mini_model_path)
    monkeypatch.setenv("CLASSIFIER_MAX_REQUEST_BYTES", "1000")
    from fastapi.testclient import TestClient

    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    with TestClient(create_app(Settings())) as c:
        resp = c.post(
            "/classify_document",
            json={"document_text": "short", "padding": "x" * 5000},
        )
        assert resp.status_code == 413
        err = resp.json()["error"]
        assert err["code"] == "PAYLOAD_TOO_LARGE"
        assert "Request body" in err["message"]
        assert "request_id" in err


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


def test_unexpected_error_returns_500(mini_model_path, monkeypatch):
    # An unexpected backend failure must surface as the 500 envelope, not leak a stack trace.
    # raise_server_exceptions=False lets the registered handler return the response instead of
    # the TestClient re-raising the exception.
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", mini_model_path)
    from fastapi.testclient import TestClient

    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    app = create_app(Settings())
    with TestClient(app, raise_server_exceptions=False) as c:

        def _boom(*_args, **_kwargs):
            raise RuntimeError("backend failure")

        monkeypatch.setattr(app.state.backend, "predict", _boom)
        resp = c.post("/classify_document", json={"document_text": "Rocket to orbit."})
    assert resp.status_code == 500
    err = resp.json()["error"]
    assert err["code"] == "INTERNAL_ERROR"
    assert "request_id" in err
