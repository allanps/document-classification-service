"""Backend selection. Maps a backend name to a constructed, ready-to-serve Backend."""

from __future__ import annotations

from pathlib import Path

from .backends.base import Backend

KNOWN_BACKENDS = ("tfidf", "embedding")


def load_backend(
    name: str,
    model_path: str | Path,
    proba_threshold: float | None = None,
    margin_threshold: float | None = None,
) -> Backend:
    name = name.lower()
    if name == "tfidf":
        from .backends.tfidf import TfidfBackend

        return TfidfBackend(
            model_path=model_path,
            proba_threshold=proba_threshold,
            margin_threshold=margin_threshold,
        )
    if name == "embedding":
        # Heavier, opt-in path. Imported lazily so the default install never needs torch.
        from .backends.embedding import EmbeddingBackend

        return EmbeddingBackend(
            model_path=model_path,
            proba_threshold=proba_threshold,
            margin_threshold=margin_threshold,
        )
    raise ValueError(f"Unknown backend '{name}'. Expected one of {KNOWN_BACKENDS}.")
