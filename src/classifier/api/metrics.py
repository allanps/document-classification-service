"""Prometheus metrics. A dedicated registry keeps test runs isolated from process globals."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "classifier_requests_total",
    "Total classification requests by route and outcome.",
    labelnames=("route", "status"),
    registry=REGISTRY,
)

PREDICTIONS = Counter(
    "classifier_predictions_total",
    "Predicted labels, including 'other' for out-of-distribution.",
    labelnames=("label",),
    registry=REGISTRY,
)

LATENCY = Histogram(
    "classifier_request_latency_seconds",
    "End-to-end request latency.",
    labelnames=("route",),
    registry=REGISTRY,
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
