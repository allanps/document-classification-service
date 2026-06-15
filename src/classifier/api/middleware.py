"""Request-scoped middleware: correlation id, structured access log, latency metric,
and an early body-size guard."""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .metrics import LATENCY, REQUESTS

REQUEST_ID_HEADER = "X-Request-ID"
log = structlog.get_logger()


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request id, bind it to the logging context, time the request, log access."""

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.unbind_contextvars("request_id", "path")
        elapsed = time.perf_counter() - start

        # Label metrics with the matched route template, collapsing everything else
        # (scanner probes, typos) into one value, so hostile or accidental paths cannot
        # grow metric cardinality without bound. The access log keeps the raw path.
        matched = request.scope.get("route")
        route = matched.path if matched is not None else "unmatched"
        LATENCY.labels(route=route).observe(elapsed)
        REQUESTS.labels(route=route, status=str(response.status_code)).inc()
        response.headers[REQUEST_ID_HEADER] = request_id
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(elapsed * 1000, 2),
            request_id=request_id,
        )
        return response


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized payloads up front using the Content-Length header."""

    def __init__(self, app, max_bytes: int):
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next) -> Response:
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > self.max_bytes:
            request_id = getattr(request.state, "request_id", "unknown")
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "PAYLOAD_TOO_LARGE",
                        "message": f"Request body exceeds {self.max_bytes} bytes",
                        "request_id": request_id,
                    }
                },
            )
        return await call_next(request)
