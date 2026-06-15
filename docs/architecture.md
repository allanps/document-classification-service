# Architecture

## Request flow

```
HTTP request
   |
   v
RequestContextMiddleware
   - assigns or accepts an X-Request-ID
   - binds it to the structured logging context
   - times the request, records latency + a request counter
   |
   v
BodySizeLimitMiddleware
   - rejects bodies over the whole-request cap from the Content-Length header, before parsing
   |
   v
FastAPI route (/classify_document, also aliased under /v1)
   - handlers are deliberately sync, so CPU-bound prediction runs in the threadpool and
     never blocks the event loop that serves health checks
   - Pydantic validates the body; failures become a structured 422
   - a per-document byte guard returns 413 for oversized text
   |
   v
Backend.predict(text)            (protocol; concrete backend chosen at startup)
   |
   v
TF-IDF vectorizer -> logistic regression -> probability vector
   |
   v
OOD rule (ood.apply)
   - reject as "other" if max_proba < proba_threshold OR margin < margin_threshold
   |
   v
ClassifyResponse { message, label, confidence, is_ood, model_version }
   - response carries the X-Request-ID header back
```

## Module boundaries

| Layer | Modules | Responsibility |
|---|---|---|
| Data | `data.py`, `config.py` | Load the corpus, normalize labels, dedup, split. Single source of truth for labels and paths. |
| Model | `pipeline.py`, `backends/` | Build, train, persist, and serve predictions. The `Backend` protocol decouples the API from any specific model. |
| OOD | `ood.py` | Compute signals (max-probability, margin, entropy), calibrate thresholds, decide rejection. Pure functions, no I/O. |
| Selection | `registry.py` | Map a backend name to a constructed backend. |
| API | `api/` | HTTP concerns only: routing, validation, errors, middleware, metrics, settings, lifespan. |

The dependency direction is one-way: the API depends on the model through the `Backend`
protocol, and the model never imports the API. Swapping the model is a configuration change.

## Backend protocol

```python
class Backend(Protocol):
    @property
    def version(self) -> str: ...
    @property
    def labels(self) -> list[str]: ...
    def predict(self, text: str) -> ClassifierResult: ...
    def predict_many(self, texts: list[str]) -> list[ClassifierResult]: ...
```

`predict_many` is one vectorized pass over the whole list; the batch endpoint relies on it
to deliver the batched throughput measured in `docs/scaling-analysis.md`.

`ClassifierResult` carries the final label, the confidence, the pre-OOD `in_domain_label`,
the `is_ood` flag, the full score distribution, and the model version. Keeping the pre-OOD
label makes the rejection decision auditable.

## Lifecycle and failure modes

- **Startup.** A lifespan handler loads the configured backend into `app.state`. If the
  artifact is missing, the app still starts: liveness stays green, readiness reports
  not-ready, and classification returns 503. This lets an orchestrator hold traffic until a
  model is present instead of crash-looping the container.
- **Per request.** Every request gets a correlation id, a structured access-log line, a
  latency observation, and a prediction counter. Errors flow through one set of handlers
  that emit a single envelope shape.
- **Timeouts.** The service sets no request timeout of its own: the hot path is
  sub-millisecond compute and the size guards bound parsing, so wall-clock limits belong
  to the fronting reverse proxy or load balancer, where they are standard.

## Configuration

All runtime configuration is environment-driven through `Settings` (prefix `CLASSIFIER_`),
documented in `.env.example`. The model backend, model path, OOD thresholds, body-size
limits, and log format are all overridable without code changes.
