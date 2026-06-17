from __future__ import annotations

import pytest

from classifier.backends.base import Backend, ClassifierResult
from classifier.backends.tfidf import TfidfBackend
from classifier.registry import load_backend


def test_backend_satisfies_protocol(mini_model_path):
    backend = TfidfBackend(mini_model_path)
    assert isinstance(backend, Backend)
    assert set(backend.labels) == {"space", "food", "sport"}


def test_predict_returns_well_formed_result(mini_model_path):
    backend = TfidfBackend(mini_model_path)
    result = backend.predict("The astronauts watched the rocket reach orbit.")
    assert isinstance(result, ClassifierResult)
    assert result.label == "space"
    assert 0.0 <= result.confidence <= 1.0
    assert abs(sum(result.scores.values()) - 1.0) < 1e-6
    assert result.model_version.startswith("tfidf-logreg")


def test_proba_override_forces_ood(mini_model_path):
    # A proba threshold above 1.0 makes every prediction fall under the bar.
    backend = TfidfBackend(mini_model_path, proba_threshold=1.01)
    result = backend.predict("The astronauts watched the rocket reach orbit.")
    assert result.label == "other"
    assert result.is_ood is True
    # The pre-override decision is preserved for traceability.
    assert result.in_domain_label == "space"


def test_margin_override_forces_ood(mini_model_path):
    # A margin threshold above 1.0 rejects everything via the margin signal.
    backend = TfidfBackend(mini_model_path, margin_threshold=1.01)
    result = backend.predict("The astronauts watched the rocket reach orbit.")
    assert result.label == "other"
    assert result.is_ood is True


def test_predict_many_matches_predict(mini_model_path):
    backend = TfidfBackend(mini_model_path)
    texts = [
        "The astronauts watched the rocket reach orbit.",
        "The chef simmered the tomato sauce with basil.",
    ]
    batch = backend.predict_many(texts)
    singles = [backend.predict(t) for t in texts]
    assert [r.label for r in batch] == [s.label for s in singles]
    assert [r.confidence for r in batch] == [s.confidence for s in singles]


def test_predict_many_empty_returns_empty(mini_model_path):
    assert TfidfBackend(mini_model_path).predict_many([]) == []


def test_load_backend_rejects_unknown_name():
    # The registry maps a backend name to a constructed backend; an unrecognized name is a
    # configuration error and must fail loudly rather than silently fall back to a default.
    with pytest.raises(ValueError, match="Unknown backend"):
        load_backend("nope", model_path="unused.joblib")
