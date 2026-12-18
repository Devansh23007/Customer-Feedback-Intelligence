"""Analysis endpoints: POST /analyze and POST /batch."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from cfip.serving.schemas import AnalyzeRequest, AnalyzeResponse, BatchRequest, BatchResponse
from cfip.serving.services.loader import LoadedModels
from cfip.serving.services.pipeline import APIError, analyze_batch

router = APIRouter()


def _require_models(request: Request) -> LoadedModels:
    """Return loaded models from app state or raise MODEL_UNAVAILABLE (503)."""
    models: LoadedModels | None = getattr(request.app.state, "models", None)
    if models is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Serving models are unavailable")
    return models


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    """Analyze a single customer review."""
    models = _require_models(request)
    request_id = uuid.uuid4().hex
    batch_response = await run_in_threadpool(
        analyze_batch, models, [payload.text], request_id=request_id
    )
    return batch_response.results[0]


@router.post("/batch", response_model=BatchResponse)
async def batch(payload: BatchRequest, request: Request) -> BatchResponse:
    """Analyze a batch of customer reviews in input order."""
    models = _require_models(request)
    request_id = uuid.uuid4().hex
    return await run_in_threadpool(analyze_batch, models, payload.texts, request_id=request_id)
