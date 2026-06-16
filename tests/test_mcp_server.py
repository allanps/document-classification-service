"""Smoke tests for the bonus MCP surface (mcp/server.py).

These pin the tool wiring and the input contract so the MCP surface cannot silently drift
from the REST API. They are hermetic: a fake backend stands in for the trained model, so they
need neither the dataset nor a trained artifact. The whole module skips when the optional
`mcp` dependency is not installed (`pip install -e '.[mcp]'`).

The server file is loaded by path rather than imported, because the repository's top-level
`mcp/` directory shares its name with the installed `mcp` package; a plain `import mcp.server`
would resolve to the dependency, not to this file.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("mcp.server.fastmcp")

from classifier.backends.base import ClassifierResult
from classifier.config import CLASS_LABELS, OOD_LABEL


def _load_server():
    server_path = Path(__file__).resolve().parents[1] / "mcp" / "server.py"
    spec = importlib.util.spec_from_file_location("doc_classification_mcp_server", server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeBackend:
    version = "fake-1"

    def predict(self, text: str) -> ClassifierResult:
        return ClassifierResult(
            label="space",
            confidence=0.91,
            in_domain_label="space",
            is_ood=False,
            scores={label: (0.91 if label == "space" else 0.01) for label in CLASS_LABELS},
            model_version="fake-1",
        )

    def predict_many(self, texts: list[str]) -> list[ClassifierResult]:
        return [self.predict(t) for t in texts]


@pytest.fixture
def server():
    module = _load_server()
    module._backend = _FakeBackend()  # bypass real model loading
    return module


def test_classify_document_happy_path(server):
    result = server.classify_document("NASA confirmed the rover reached the crater rim today.")
    assert result["label"] == "space"
    assert result["is_ood"] is False
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["model_version"] == "fake-1"


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_classify_document_rejects_blank(server, text):
    with pytest.raises(ValueError, match="empty or whitespace"):
        server.classify_document(text)


def test_classify_document_rejects_oversize(server):
    huge = "x" * 1_000_001  # one byte over the 1 MB default document limit
    with pytest.raises(ValueError, match="byte limit"):
        server.classify_document(huge)


def test_explain_classification_happy_path(server):
    result = server.explain_classification("A normal in-domain document about space.", top_k=3)
    assert len(result["top_scores"]) == 3
    assert {"max_probability", "margin", "normalized_entropy"} <= result["signals"].keys()


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_explain_classification_rejects_nonpositive_top_k(server, top_k):
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        server.explain_classification("Some document text.", top_k=top_k)


def test_explain_classification_rejects_blank(server):
    with pytest.raises(ValueError, match="empty or whitespace"):
        server.explain_classification("   ", top_k=3)


def test_list_categories(server):
    result = server.list_categories()
    assert result["categories"] == list(CLASS_LABELS)
    assert len(result["categories"]) == 10
    assert result["out_of_distribution_label"] == OOD_LABEL
    assert OOD_LABEL not in result["categories"]
