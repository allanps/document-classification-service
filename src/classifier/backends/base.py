"""Backend contract shared by every inference implementation.

A backend turns raw text into a ClassifierResult. The API layer depends only on this
protocol, so swapping TF-IDF for an embedding model is a configuration change, not a
code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ClassifierResult:
    """Outcome of classifying one document.

    label:            the returned category, already including OOD override
    confidence:       top-class probability (the OOD decision signal)
    in_domain_label:  argmax class before any OOD override was applied
    is_ood:           whether the document was rejected as out-of-distribution
    scores:           full probability distribution over the in-distribution classes
    model_version:    identifier of the backend and trained artifact
    """

    label: str
    confidence: float
    in_domain_label: str
    is_ood: bool
    scores: dict[str, float]
    model_version: str


@runtime_checkable
class Backend(Protocol):
    @property
    def version(self) -> str: ...

    @property
    def labels(self) -> list[str]: ...

    def predict(self, text: str) -> ClassifierResult: ...

    def predict_many(self, texts: list[str]) -> list[ClassifierResult]: ...
