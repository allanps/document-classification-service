"""TF-IDF plus linear classifier backend.

Loads a persisted scikit-learn pipeline and turns its probabilities into a
ClassifierResult, applying the calibrated two-signal OOD rule stored alongside the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .. import ood
from .base import ClassifierResult


class TfidfBackend:
    def __init__(
        self,
        model_path: str | Path,
        proba_threshold: float | None = None,
        margin_threshold: float | None = None,
    ):
        artifact: dict[str, Any] = joblib.load(model_path)
        self._pipeline = artifact["pipeline"]
        self._labels: list[str] = list(artifact["labels"])
        self._version: str = artifact["model_version"]
        stored = artifact["ood"]
        # Runtime overrides win over the calibrated values baked into the artifact.
        self._ood = ood.OODConfig(
            proba_threshold=(
                proba_threshold if proba_threshold is not None else float(stored["proba_threshold"])
            ),
            margin_threshold=(
                margin_threshold
                if margin_threshold is not None
                else float(stored["margin_threshold"])
            ),
        )

    @property
    def version(self) -> str:
        return self._version

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def ood_config(self) -> ood.OODConfig:
        return self._ood

    def _result(self, probs) -> ClassifierResult:
        scores = {label: float(p) for label, p in zip(self._labels, probs, strict=True)}
        in_domain_label = max(scores, key=scores.__getitem__)
        confidence = scores[in_domain_label]
        top_margin = ood.margin(list(scores.values()))
        label, is_ood = ood.apply(in_domain_label, confidence, top_margin, self._ood)
        return ClassifierResult(
            label=label,
            confidence=confidence,
            in_domain_label=in_domain_label,
            is_ood=is_ood,
            scores=scores,
            model_version=self._version,
        )

    def predict(self, text: str) -> ClassifierResult:
        return self._result(self._pipeline.predict_proba([text])[0])

    def predict_many(self, texts: list[str]) -> list[ClassifierResult]:
        """Vectorize and score the whole list in one pass. This is the batched path that
        amortizes the per-call overhead; see docs/scaling-analysis.md."""
        if not texts:
            return []
        return [self._result(row) for row in self._pipeline.predict_proba(texts)]
