from __future__ import annotations

from pathlib import Path

from classifier.data import (
    load_ood_documents,
    load_training_corpus,
    stratified_split,
)


def _write(root: Path, folder: str, name: str, text: str) -> None:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")


def test_intra_class_duplicates_collapsed(tmp_path: Path):
    _write(tmp_path, "sport", "a.txt", "The team won the match.")
    _write(tmp_path, "sport", "b.txt", "the team won the match.  ")  # same after fold+strip
    _write(tmp_path, "sport", "c.txt", "A completely different sentence about running.")
    ds = load_training_corpus(tmp_path)
    assert ds.duplicates_removed == 1
    assert len(ds.documents) == 2


def test_cross_label_conflict_dropped(tmp_path: Path):
    _write(tmp_path, "sport", "a.txt", "Shared ambiguous text body.")
    _write(tmp_path, "food", "a.txt", "Shared ambiguous text body.")
    _write(tmp_path, "food", "b.txt", "A unique food sentence about bread.")
    ds = load_training_corpus(tmp_path)
    assert ds.cross_label_conflicts == 1
    # Both conflicting copies removed; only the unique food doc survives.
    assert [d.label for d in ds.documents] == ["food"]


def test_label_normalization_technologie(tmp_path: Path):
    _write(tmp_path, "technologie", "a.txt", "A sentence about chips and software.")
    ds = load_training_corpus(tmp_path)
    assert ds.documents[0].label == "technology"


def test_ood_folder_loaded_separately(tmp_path: Path):
    _write(tmp_path, "other", "o1.txt", "Unrelated narrative text.")
    ood_docs = load_ood_documents(tmp_path)
    assert len(ood_docs) == 1
    assert ood_docs[0].label == "other"


def test_stratified_split_shapes(tmp_path: Path):
    for i in range(10):
        _write(tmp_path, "sport", f"s{i}.txt", f"sport document number {i} about games")
        _write(tmp_path, "food", f"f{i}.txt", f"food document number {i} about cooking")
    ds = load_training_corpus(tmp_path)
    xtr, xva, ytr, yva = stratified_split(ds, test_size=0.2, seed=1)
    assert len(xtr) == len(ytr) == 16
    assert len(xva) == len(yva) == 4
    assert set(yva) == {"sport", "food"}


def test_latin1_fallback_decodes(tmp_path: Path):
    # A byte that is invalid UTF-8 but valid latin-1 must not abort loading: the reader falls
    # back to latin-1 so one odd file cannot break a training run. 0xe9 decodes to "e-acute".
    d = tmp_path / "sport"
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.txt").write_bytes(b"a match at the caf\xe9 downtown")
    ds = load_training_corpus(tmp_path)
    assert len(ds.documents) == 1
    assert "café" in ds.documents[0].text
