"""JWT authentication for the demo deployment."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..config import CLASS_LABELS, OOD_LABEL
from .errors import UnauthorizedError
from .schemas import CategoriesResponse, TokenRequest, TokenResponse
from .settings import Settings

bearer_scheme = HTTPBearer(auto_error=False)
auth_router = APIRouter(tags=["auth"])


def create_access_token(*, subject: str, secret: str, expires_minutes: int) -> tuple[str, int]:
    now = datetime.now(UTC)
    expires_in = expires_minutes * 60
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(minutes=expires_minutes),
    }
    token = jwt.encode(payload, secret, algorithm="HS256")
    return token, expires_in


def decode_access_token(token: str, secret: str) -> str:
    payload = jwt.decode(token, secret, algorithms=["HS256"])
    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise jwt.InvalidTokenError("missing subject")
    return subject


async def require_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str | None:
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return None
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Missing or invalid Authorization header")
    try:
        return decode_access_token(credentials.credentials, settings.jwt_secret)
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("Invalid or expired token") from exc


@auth_router.post("/auth/token", response_model=TokenResponse, summary="Issue a demo JWT")
def issue_token(req: TokenRequest, request: Request) -> TokenResponse:
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        raise UnauthorizedError("Authentication is disabled on this deployment")
    if req.username != settings.demo_username or req.password != settings.demo_password:
        raise UnauthorizedError("Invalid username or password")
    token, expires_in = create_access_token(
        subject=req.username,
        secret=settings.jwt_secret,
        expires_minutes=settings.jwt_exp_minutes,
    )
    return TokenResponse(access_token=token, expires_in=expires_in)


@auth_router.get(
    "/v1/categories",
    response_model=CategoriesResponse,
    summary="List supported categories",
)
def list_categories() -> CategoriesResponse:
    return CategoriesResponse(categories=list(CLASS_LABELS), out_of_distribution_label=OOD_LABEL)
