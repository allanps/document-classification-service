"""Request and response models. These also drive the OpenAPI schema at /docs."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ClassifyRequest(BaseModel):
    document_text: str = Field(
        ...,
        description="Raw text of the document to classify.",
        json_schema_extra={"example": "NASA confirmed the rover reached the crater rim today."},
    )

    @field_validator("document_text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("document_text must not be empty or whitespace-only")
        return value


class ClassifyResponse(BaseModel):
    message: str = Field(default="Classification successful")
    label: str = Field(description="Predicted category, or 'other' if out-of-distribution.")
    confidence: float = Field(description="Probability of the top class, in [0, 1].")
    is_ood: bool = Field(description="True when the document was rejected as out-of-distribution.")
    model_version: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Classification successful",
                "label": "space",
                "confidence": 0.92,
                "is_ood": False,
                "model_version": "tfidf-logreg-45501feat-793docs",
            }
        }
    }


class BatchClassifyRequest(BaseModel):
    # The 512-item cap bounds per-request memory and keeps worst-case latency predictable;
    # bulk callers page through larger sets with multiple requests.
    documents: list[str] = Field(..., min_length=1, max_length=512)

    @field_validator("documents")
    @classmethod
    def no_blank_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("each document must not be empty or whitespace-only")
        return value


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    backend: str


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class CategoriesResponse(BaseModel):
    categories: list[str]
    out_of_distribution_label: str


class ExplainRequest(BaseModel):
    document_text: str = Field(
        ...,
        description="Raw text of the document to explain.",
    )
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("document_text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("document_text must not be empty or whitespace-only")
        return value


class ExplainResponse(BaseModel):
    label: str
    in_domain_label: str
    is_ood: bool
    confidence: float
    model_version: str
    top_scores: list[dict[str, float | str]]
    signals: dict[str, float]
