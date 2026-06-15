"""FastAPI application factory.

The model is loaded once during startup and stored on app.state. If the artifact is
missing, the app still starts and answers liveness, but readiness reports not-ready and
classification returns 503. That separation is what lets an orchestrator hold traffic
until the model is in place instead of crash-looping the container.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from .. import __version__
from ..registry import load_backend
from .errors import (
    AppError,
    app_error_handler,
    unhandled_error_handler,
    validation_error_handler,
)
from .logging import configure_logging
from .middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from .routes import classify_router, ops_router
from .settings import Settings, get_settings

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    try:
        app.state.backend = load_backend(
            name=settings.model_backend,
            model_path=settings.model_path,
            proba_threshold=settings.ood_proba_threshold,
            margin_threshold=settings.ood_margin_threshold,
        )
        log.info(
            "model_loaded",
            backend=settings.model_backend,
            version=app.state.backend.version,
            path=settings.model_path,
        )
    except FileNotFoundError:
        app.state.backend = None
        log.error(
            "model_artifact_missing",
            path=settings.model_path,
            hint="run `make train` to create artifacts/model.joblib",
        )
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)

    app = FastAPI(
        title="Document Classification API",
        version=__version__,
        summary="Classify documents into ten topical categories, rejecting unknown topics "
        "as 'other'.",
        lifespan=lifespan,
    )
    app.state.settings = settings

    # Outermost middleware is added last. RequestContext must wrap BodySizeLimit so a
    # rejected oversized request still gets a request id, an access log line, and metrics.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_document_bytes)
    app.add_middleware(RequestContextMiddleware)

    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)

    # The brief mandates the exact endpoint POST /classify_document, so the classification
    # router is served at the root. It is also mounted under /v1 as a forward-compatible
    # alias: a future /v2 can change the contract while /v1 keeps serving (see ADR-004).
    app.include_router(classify_router)
    app.include_router(classify_router, prefix="/v1")
    app.include_router(ops_router)
    return app


app = create_app()
