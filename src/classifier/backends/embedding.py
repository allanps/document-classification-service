"""Sentence-embedding backend (opt-in).

A sentence-transformer encodes each document into a dense vector; a logistic-regression head
maps the vector to the ten classes. The same two-signal OOD rule applies on top.

This path is heavier than the default TF-IDF model (it pulls in torch and a transformer) and
is provided for cases where semantic similarity helps, for example short or paraphrased
text. It is gated behind the `embedding` optional dependency, so the default install never
needs torch. All heavy imports are local to keep module import cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .. import ood
from ..config import RANDOM_SEED
from .base import ClassifierResult

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _require_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The embedding backend needs the 'embedding' extra. "
            "Install it with: pip install -e '.[embedding]'"
        ) from exc
    return SentenceTransformer


class EmbeddingBackend:
    def __init__(
        self,
        model_path: str | Path,
        proba_threshold: float | None = None,
        margin_threshold: float | None = None,
    ):
        SentenceTransformer = _require_sentence_transformers()
        artifact: dict[str, Any] = joblib.load(model_path)
        self._head = artifact["head"]
        self._labels: list[str] = list(artifact["labels"])
        self._version: str = artifact["model_version"]
        self._encoder = SentenceTransformer(artifact["model_name"])
        stored = artifact["ood"]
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
        embedding = self._encoder.encode([text], normalize_embeddings=True)
        return self._result(self._head.predict_proba(embedding)[0])

    def predict_many(self, texts: list[str]) -> list[ClassifierResult]:
        """Encode and score the whole list in one pass, batching the encoder."""
        if not texts:
            return []
        embeddings = self._encoder.encode(texts, normalize_embeddings=True)
        return [self._result(row) for row in self._head.predict_proba(embeddings)]


def train_embedding_model(
    model_path: str | Path,
    encoder_name: str = DEFAULT_MODEL_NAME,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Encode the corpus, fit a logistic-regression head, calibrate OOD, and persist."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    from ..data import load_training_corpus, stratified_split

    SentenceTransformer = _require_sentence_transformers()
    encoder = SentenceTransformer(encoder_name)

    dataset = load_training_corpus()
    x_train, x_val, y_train, y_val = stratified_split(dataset, test_size=test_size, seed=seed)
    emb_train = encoder.encode(x_train, normalize_embeddings=True, show_progress_bar=False)
    emb_val = encoder.encode(x_val, normalize_embeddings=True, show_progress_bar=False)

    head = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced", random_state=seed)
    head.fit(emb_train, y_train)
    labels = list(head.classes_)

    val_probs = head.predict_proba(emb_val)
    val_pred = [labels[i] for i in val_probs.argmax(axis=1)]
    macro_f1 = float(f1_score(y_val, val_pred, average="macro"))
    accuracy = float(accuracy_score(y_val, val_pred))

    correct_max, correct_margin = [], []
    for i, (pred, gold) in enumerate(zip(val_pred, y_val, strict=True)):
        if pred == gold:
            row = np.sort(val_probs[i])[::-1]
            correct_max.append(float(row[0]))
            correct_margin.append(float(row[0] - row[1]))
    ood_config = ood.calibrate(correct_max, correct_margin)

    artifact = {
        "head": head,
        "model_name": encoder_name,
        "labels": labels,
        "ood": {
            "proba_threshold": ood_config.proba_threshold,
            "margin_threshold": ood_config.margin_threshold,
        },
        "model_version": f"embedding-{encoder_name.split('/')[-1]}-{len(x_train)}docs",
        "metadata": {"macro_f1": macro_f1, "accuracy": accuracy, "n_train": len(x_train)},
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact
