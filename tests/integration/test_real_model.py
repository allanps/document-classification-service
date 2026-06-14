"""End-to-end checks against the real trained artifact and the real dataset.

Skipped automatically when the model has not been trained yet (fresh clone before
`make train`), so the core suite stays hermetic while these run in a full environment.
Assertions use held-out real documents rather than hand-written sentences, which is both
more honest and more robust than crafting inputs that happen to classify a certain way.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from classifier.config import DEFAULT_MODEL_PATH
from classifier.data import load_ood_documents, load_training_corpus, stratified_split

pytestmark = pytest.mark.skipif(
    not Path(DEFAULT_MODEL_PATH).exists(),
    reason="real model artifact not present; run `make train`",
)


@pytest.fixture(scope="module")
def artifact():
    return joblib.load(DEFAULT_MODEL_PATH)


@pytest.fixture(scope="module")
def val_split(artifact):
    cfg = artifact["metadata"]["config"]
    ds = load_training_corpus()
    _, x_val, _, y_val = stratified_split(ds, test_size=cfg["test_size"], seed=cfg["seed"])
    return x_val, y_val


@pytest.fixture()
def real_client(monkeypatch):
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    with TestClient(create_app(Settings())) as c:
        yield c


def test_validation_accuracy_is_high(artifact, val_split):
    x_val, y_val = val_split
    pipeline = artifact["pipeline"]
    labels = list(artifact["labels"])
    pred = [labels[i] for i in pipeline.predict_proba(x_val).argmax(axis=1)]
    correct = sum(p == g for p, g in zip(pred, y_val, strict=True))
    assert correct / len(y_val) >= 0.95


def test_ood_documents_mostly_rejected(real_client):
    # The six held-out "other" documents should be rejected as out-of-distribution.
    rejected = 0
    for doc in load_ood_documents():
        resp = real_client.post("/v1/classify_document", json={"document_text": doc.text})
        assert resp.status_code == 200
        if resp.json()["label"] == "other":
            rejected += 1
    assert rejected >= 5  # operating point catches all six; allow one for robustness


def test_real_document_round_trips_through_api(real_client, val_split):
    # Classify a real held-out document end to end and confirm the API returns its label.
    x_val, y_val = val_split
    sample = next(
        (text, label) for text, label in zip(x_val, y_val, strict=True) if label == "space"
    )
    resp = real_client.post("/v1/classify_document", json={"document_text": sample[0]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "space"
    assert body["is_ood"] is False


def test_explicit_unrelated_text_rejected(real_client):
    text = "This is a text that has nothing to do with any of the common topics at all."
    resp = real_client.post("/v1/classify_document", json={"document_text": text})
    assert resp.status_code == 200
    assert resp.json()["label"] == "other"
    assert resp.json()["is_ood"] is True
