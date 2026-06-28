"""Runtime settings, sourced from environment variables with safe defaults."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import DEFAULT_MODEL_PATH


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLASSIFIER_", env_file=".env", extra="ignore")

    model_backend: str = Field(default="tfidf")
    model_path: str = Field(default=str(DEFAULT_MODEL_PATH))
    ood_proba_threshold: float | None = Field(default=None)
    ood_margin_threshold: float | None = Field(default=None)
    # Two distinct size guards: the whole-request cap must be large enough to hold a full
    # batch, while the per-document cap bounds any single text. Keeping them separate is
    # what makes the per-document guard reachable on the batch endpoint.
    max_request_bytes: int = Field(default=16_000_000, ge=1)
    max_document_bytes: int = Field(default=1_000_000, ge=1)
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=True)
    auth_enabled: bool = Field(default=False)
    jwt_secret: str = Field(default="change-me-in-production")
    jwt_exp_minutes: int = Field(default=60, ge=1)
    demo_username: str = Field(default="demo")
    demo_password: str = Field(default="demo")
    cors_origins: str = Field(
        default="*",
        description="Comma-separated allowed CORS origins. Use * for local demo.",
    )
    serve_frontend: bool = Field(default=False)
    frontend_dist: str = Field(default="frontend/dist")


def get_settings() -> Settings:
    return Settings()
