"""Dataset loading, exact-duplicate removal, and a stratified train/validation split.

The training corpus is the ten in-distribution class folders. The "other" folder is
loaded separately and only ever used to probe out-of-distribution behaviour.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .config import (
    CLASS_LABELS,
    DATA_RAW_DIR,
    FOLDER_TO_LABEL,
    OOD_LABEL,
    RANDOM_SEED,
)


@dataclass(frozen=True)
class Document:
    text: str
    label: str
    source: str  # "<folder>/<filename>", kept for traceability in reports


@dataclass
class Dataset:
    documents: list[Document]
    duplicates_removed: int = 0
    cross_label_conflicts: int = 0
    skipped_folders: list[str] = field(default_factory=list)

    @property
    def texts(self) -> list[str]:
        return [d.text for d in self.documents]

    @property
    def labels(self) -> list[str]:
        return [d.label for d in self.documents]


def _read_text(path: Path) -> str:
    # The corpus is UTF-8 clean, but latin-1 is a lossless byte fallback so a single
    # odd file can never abort a training run.
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _fingerprint(text: str) -> str:
    return hashlib.md5(text.strip().casefold().encode("utf-8", "ignore")).hexdigest()


def load_training_corpus(raw_dir: Path | None = None) -> Dataset:
    """Load the ten class folders, dropping exact duplicates and cross-label collisions.

    Duplicate handling matters here: a document repeated across the train and validation
    folds would leak and inflate metrics. Exact (case-insensitive, whitespace-trimmed)
    duplicates within a label are collapsed to one copy. The same text appearing under
    two different labels is ambiguous supervision, so every copy is dropped.
    """
    raw_dir = raw_dir or DATA_RAW_DIR
    by_fingerprint: dict[str, Document] = {}
    conflicts: set[str] = set()
    duplicates_removed = 0
    skipped: list[str] = []

    for folder, label in FOLDER_TO_LABEL.items():
        folder_path = raw_dir / folder
        if not folder_path.is_dir():
            skipped.append(folder)
            continue
        for file_path in sorted(folder_path.glob("*.txt")):
            text = _read_text(file_path)
            if not text.strip():
                continue
            fp = _fingerprint(text)
            source = f"{folder}/{file_path.name}"
            existing = by_fingerprint.get(fp)
            if existing is None:
                by_fingerprint[fp] = Document(text=text, label=label, source=source)
            elif existing.label == label:
                duplicates_removed += 1
            else:
                conflicts.add(fp)

    documents = [d for fp, d in by_fingerprint.items() if fp not in conflicts]
    documents.sort(key=lambda d: d.source)
    return Dataset(
        documents=documents,
        duplicates_removed=duplicates_removed,
        cross_label_conflicts=len(conflicts),
        skipped_folders=skipped,
    )


def load_ood_documents(raw_dir: Path | None = None) -> list[Document]:
    """Load the held-out "other" folder used only for OOD evaluation."""
    raw_dir = raw_dir or DATA_RAW_DIR
    folder_path = raw_dir / OOD_LABEL
    docs: list[Document] = []
    if not folder_path.is_dir():
        return docs
    for file_path in sorted(folder_path.glob("*.txt")):
        text = _read_text(file_path)
        if text.strip():
            docs.append(
                Document(text=text, label=OOD_LABEL, source=f"{OOD_LABEL}/{file_path.name}")
            )
    return docs


def stratified_split(
    dataset: Dataset,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (train_texts, train_labels, val_texts, val_labels), stratified per class.

    A thin wrapper over scikit-learn's splitter, imported lazily so that modules which
    only need label metadata do not pay for the sklearn import.
    """
    from sklearn.model_selection import train_test_split

    texts = dataset.texts
    labels = dataset.labels
    if not texts:
        raise ValueError(
            f"No training documents found. Expected class folders under {DATA_RAW_DIR}."
        )
    return train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )


def class_distribution(dataset: Dataset) -> dict[str, int]:
    counts = dict.fromkeys(CLASS_LABELS, 0)
    for label in dataset.labels:
        counts[label] = counts.get(label, 0) + 1
    return counts
