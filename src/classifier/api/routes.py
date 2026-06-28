"""HTTP routes. The classifier is read from app.state, populated at startup."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..backends.base import Backend, ClassifierResult
from ..explain import build_explanation
from .auth import require_auth
from .errors import ModelNotLoadedError, PayloadTooLargeError
from .metrics import PREDICTIONS, REGISTRY
from .schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    ErrorResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ReadyResponse,
)
from .settings import Settings

# Two routers. The classification router is mounted twice in app.py: once at the root so
# the brief's exact endpoint POST /classify_document resolves, and once under /v1 as a
# forward-compatible alias (see ADR-004). The operational router is mounted once, unversioned.
classify_router = APIRouter()
ops_router = APIRouter()

# Advertised on the classification routes so /docs shows the envelope the error handlers
# actually emit. Without this, FastAPI documents its default HTTPValidationError shape for
# 422, which is not what callers receive.
ERROR_RESPONSES = {
    401: {"model": ErrorResponse, "description": "Missing or invalid bearer token"},
    422: {"model": ErrorResponse, "description": "Validation failed"},
    413: {"model": ErrorResponse, "description": "Document exceeds the configured size limit"},
    503: {"model": ErrorResponse, "description": "Model not loaded; the service is not ready"},
    500: {"model": ErrorResponse, "description": "Unexpected server error"},
}


def _backend(request: Request) -> Backend:
    backend = getattr(request.app.state, "backend", None)
    if backend is None:
        raise ModelNotLoadedError("Model is not loaded; the service is not ready")
    return backend


def _guard_size(text: str, settings: Settings) -> None:
    if len(text.encode("utf-8")) > settings.max_document_bytes:
        raise PayloadTooLargeError(
            f"document_text exceeds the {settings.max_document_bytes} byte limit"
        )


def _to_response(result: ClassifierResult) -> ClassifyResponse:
    PREDICTIONS.labels(label=result.label).inc()
    return ClassifyResponse(
        label=result.label,
        confidence=round(result.confidence, 4),
        is_ood=result.is_ood,
        model_version=result.model_version,
    )


@classify_router.post(
    "/classify_document",
    response_model=ClassifyResponse,
    responses=ERROR_RESPONSES,
    tags=["classification"],
    summary="Classify a single document",
)
def classify_document(
    req: ClassifyRequest,
    request: Request,
    _user: str | None = Depends(require_auth),
) -> ClassifyResponse:
    # Deliberately sync: prediction is CPU-bound, so FastAPI runs these handlers in its
    # threadpool instead of blocking the event loop (a 512-document batch is ~200 ms of
    # pure compute). Liveness and readiness stay responsive under classification load.
    settings: Settings = request.app.state.settings
    _guard_size(req.document_text, settings)
    backend = _backend(request)
    return _to_response(backend.predict(req.document_text))


@classify_router.post(
    "/classify_batch",
    response_model=BatchClassifyResponse,
    responses=ERROR_RESPONSES,
    tags=["classification"],
    summary="Classify many documents in one call",
)
def classify_batch(
    req: BatchClassifyRequest,
    request: Request,
    _user: str | None = Depends(require_auth),
) -> BatchClassifyResponse:
    # Sync for the same reason as classify_document; see the comment there.
    settings: Settings = request.app.state.settings
    for text in req.documents:
        _guard_size(text, settings)
    backend = _backend(request)
    # One vectorized pass over the whole list, not a per-document loop, so the batch endpoint
    # actually realizes the batched throughput in docs/scaling-analysis.md.
    results = [_to_response(result) for result in backend.predict_many(req.documents)]
    return BatchClassifyResponse(results=results)


@classify_router.post(
    "/explain_classification",
    response_model=ExplainResponse,
    responses=ERROR_RESPONSES,
    tags=["classification"],
    summary="Explain a classification with top-k scores and OOD signals",
)
def explain_classification(
    req: ExplainRequest,
    request: Request,
    _user: str | None = Depends(require_auth),
) -> ExplainResponse:
    settings: Settings = request.app.state.settings
    _guard_size(req.document_text, settings)
    backend = _backend(request)
    return ExplainResponse(**build_explanation(backend.predict(req.document_text), req.top_k))


@ops_router.get("/health", response_model=HealthResponse, tags=["ops"], summary="Liveness probe")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@ops_router.get("/ready", tags=["ops"], summary="Readiness probe")
async def ready(request: Request) -> Response:
    settings: Settings = request.app.state.settings
    backend = getattr(request.app.state, "backend", None)
    loaded = backend is not None
    payload = ReadyResponse(
        status="ready" if loaded else "not_ready",
        model_loaded=loaded,
        model_version=backend.version if loaded else None,
        backend=settings.model_backend,
    )
    status_code = 200 if loaded else 503
    return Response(
        content=payload.model_dump_json(),
        media_type="application/json",
        status_code=status_code,
    )


@ops_router.get("/metrics", tags=["ops"], summary="Prometheus metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
