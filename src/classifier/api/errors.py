"""Error types and exception handlers producing a single structured error envelope.

Every error response has the shape:
    {"error": {"code": "...", "message": "...", "request_id": "..."}}
so clients can branch on a stable machine-readable code and quote the request id when
reporting an issue.
"""

from __future__ import annotations

import structlog
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

log = structlog.get_logger()


class AppError(Exception):
    """Base for errors that map to a deterministic HTTP status and code.

    Status codes are plain integers: Starlette has renamed its 413 and 422 constants
    across versions, and the numbers are stable where the names are not.
    """

    status_code: int = 500
    code: str = "INTERNAL_ERROR"

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "PAYLOAD_TOO_LARGE"


class ModelNotLoadedError(AppError):
    status_code = 503
    code = "MODEL_NOT_LOADED"


class UnauthorizedError(AppError):
    status_code = 401
    code = "UNAUTHORIZED"


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _envelope(code: str, message: str, request_id: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    rid = _request_id(request)
    log.warning("app_error", code=exc.code, message=exc.message, request_id=rid)
    return _envelope(exc.code, exc.message, rid, exc.status_code)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    rid = _request_id(request)
    detail = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
    )
    log.info("validation_error", detail=detail, request_id=rid)
    return _envelope("VALIDATION_ERROR", detail or "Invalid request body", rid, 422)


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    rid = _request_id(request)
    log.error("unhandled_error", error=str(exc), request_id=rid, exc_info=exc)
    return _envelope("INTERNAL_ERROR", "An unexpected error occurred", rid, 500)
