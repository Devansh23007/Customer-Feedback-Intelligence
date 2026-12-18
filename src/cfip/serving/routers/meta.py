"""Metadata endpoints: GET /health and GET /models."""

from __future__ import annotations

from fastapi import APIRouter, Request

from cfip.serving.schemas import HealthResponse, ModelInfo, ModelsResponse
from cfip.serving.services.loader import LoadedModels
from cfip.serving.services.pipeline import APIError

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return service health status."""
    models: LoadedModels | None = getattr(request.app.state, "models", None)
    if models is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Serving models are unavailable")
    return HealthResponse(status="ok")


@router.get("/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    """Return loaded model names, versions, dataset hashes, and metrics summaries."""
    models: LoadedModels | None = getattr(request.app.state, "models", None)
    if models is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Serving models are unavailable")
    return ModelsResponse(
        models={key: ModelInfo(**meta) for key, meta in models.model_metadata.items()}
    )
