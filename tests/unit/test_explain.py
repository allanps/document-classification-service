from __future__ import annotations

from classifier.backends.base import ClassifierResult
from classifier.explain import build_explanation


def test_build_explanation_shape():
    result = ClassifierResult(
        label="space",
        confidence=0.91,
        in_domain_label="space",
        is_ood=False,
        scores={"space": 0.91, "food": 0.04, "sport": 0.05},
        model_version="test-model",
    )
    payload = build_explanation(result, top_k=2)
    assert payload["label"] == "space"
    assert payload["model_version"] == "test-model"
    assert len(payload["top_scores"]) == 2
    assert payload["top_scores"][0]["label"] == "space"
    assert payload["signals"]["max_probability"] == 0.91
