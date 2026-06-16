"""Model Context Protocol server exposing the document classifier as tools.

Bonus surface (see decisions/ADR-005). It reuses the same Backend.predict that the REST API
uses, so there is no separate inference path to keep in sync. Runs over stdio, which is the
simplest transport to demonstrate locally and to wire into Claude Desktop, Cursor, or an
internal agent.

Run it from the repository root:

    python mcp/server.py

Requires the model artifact (run `make train`) and the `mcp` optional dependency
(`pip install -e '.[mcp]'`).
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from classifier.api.settings import get_settings
from classifier.config import CLASS_LABELS, OOD_LABEL
from classifier.ood import margin, normalized_entropy
from classifier.registry import load_backend

server = FastMCP("document-classification-service")
_backend = None


def _get_backend():
    global _backend
    if _backend is None:
        settings = get_settings()
        _backend = load_backend(
            name=settings.model_backend,
            model_path=settings.model_path,
            proba_threshold=settings.ood_proba_threshold,
            margin_threshold=settings.ood_margin_threshold,
        )
    return _backend


def _validate_text(document_text: str) -> None:
    """Mirror the REST input contract so the two surfaces never diverge: reject blank or
    whitespace-only text, and reject documents past the same byte limit the API enforces.
    A FastMCP tool that raises surfaces the message to the caller as a tool error."""
    if not document_text or not document_text.strip():
        raise ValueError("document_text must not be empty or whitespace-only")
    limit = get_settings().max_document_bytes
    if len(document_text.encode("utf-8")) > limit:
        raise ValueError(f"document_text exceeds the {limit} byte limit")


@server.tool()
def classify_document(document_text: str) -> dict:
    """Classify a document into one of ten topical categories, or 'other' if it belongs to
    none of them. Returns the label, the top-class confidence, and an out-of-distribution
    flag."""
    _validate_text(document_text)
    result = _get_backend().predict(document_text)
    return {
        "label": result.label,
        "confidence": round(result.confidence, 4),
        "is_ood": result.is_ood,
        "model_version": result.model_version,
    }


@server.tool()
def explain_classification(document_text: str, top_k: int = 5) -> dict:
    """Explain a classification: the top-k class probabilities plus the confidence signals
    (max probability, top-two margin, normalized entropy) that drive the out-of-distribution
    decision. Useful for auditing why a document was accepted or rejected."""
    _validate_text(document_text)
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    result = _get_backend().predict(document_text)
    ranked = sorted(result.scores.items(), key=lambda kv: kv[1], reverse=True)
    probs = list(result.scores.values())
    return {
        "label": result.label,
        "in_domain_label": result.in_domain_label,
        "is_ood": result.is_ood,
        "top_scores": [{"label": k, "probability": round(v, 4)} for k, v in ranked[:top_k]],
        "signals": {
            "max_probability": round(max(probs), 4),
            "margin": round(margin(probs), 4),
            "normalized_entropy": round(normalized_entropy(probs), 4),
        },
    }


@server.tool()
def list_categories() -> dict:
    """List the ten in-distribution categories and the out-of-distribution label."""
    return {"categories": list(CLASS_LABELS), "out_of_distribution_label": OOD_LABEL}


if __name__ == "__main__":
    server.run()
