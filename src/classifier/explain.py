"""Shared explanation builder for REST and MCP surfaces."""

from __future__ import annotations

from classifier.backends.base import ClassifierResult
from classifier.ood import margin, normalized_entropy


def build_explanation(result: ClassifierResult, top_k: int = 5) -> dict:
    ranked = sorted(result.scores.items(), key=lambda kv: kv[1], reverse=True)
    probs = list(result.scores.values())
    return {
        "label": result.label,
        "in_domain_label": result.in_domain_label,
        "is_ood": result.is_ood,
        "confidence": round(result.confidence, 4),
        "model_version": result.model_version,
        "top_scores": [
            {"label": label, "probability": round(prob, 4)} for label, prob in ranked[:top_k]
        ],
        "signals": {
            "max_probability": round(max(probs), 4),
            "margin": round(margin(probs), 4),
            "normalized_entropy": round(normalized_entropy(probs), 4),
        },
    }
