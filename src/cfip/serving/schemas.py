"""Pydantic request, response, and error schemas for the CFIP serving API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Single-review analysis request."""

    text: str


class BatchRequest(BaseModel):
    """Batch review analysis request."""

    texts: list[str]


class SentimentScores(BaseModel):
    """Class probability scores for sentiment."""

    neg: float
    neu: float
    pos: float


class SentimentResult(BaseModel):
    """Predicted sentiment label and class probabilities."""

    label: str
    scores: SentimentScores


class AspectResult(BaseModel):
    """Extracted aspect term, polarity, character span, and confidence."""

    term: str
    polarity: str
    start: int
    end: int
    confidence: float


class EntityResult(BaseModel):
    """Extracted named entity span and label."""

    text: str
    label: str
    start: int
    end: int


class AnalyzeResponse(BaseModel):
    """Unified single-review analysis response."""

    request_id: str
    sentiment: SentimentResult
    aspects: list[AspectResult]
    entities: list[EntityResult]
    note: str | None = None
    model_versions: dict[str, str]
    latency_ms: int


class BatchResponse(BaseModel):
    """Batch analysis response preserving input order."""

    request_id: str
    results: list[AnalyzeResponse]
    model_versions: dict[str, str]
    latency_ms: int


class ErrorDetail(BaseModel):
    """Machine-readable error code and human-readable message."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Top-level error payload per DESIGN.md Sec 3.4."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Liveness/readiness response."""

    status: str


class ModelInfo(BaseModel):
    """Metadata for one configured model artifact."""

    name: str
    version: str
    dataset_hash: str | None = None
    metrics_summary: dict[str, Any] = Field(default_factory=dict)
    loaded: bool


class ModelsResponse(BaseModel):
    """Model inventory response for GET /models."""

    models: dict[str, ModelInfo]
