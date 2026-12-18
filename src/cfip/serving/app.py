"""FastAPI application entrypoint with lifespan model loading."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from cfip.serving.routers import analyze, meta
from cfip.serving.services.loader import load_models
from cfip.serving.services.pipeline import APIError
from cfip.utils.config import load_yaml

LOGGER = logging.getLogger(__name__)
DEFAULT_SERVING_CONFIG = "configs/serving.yaml"


def _load_serving_config() -> dict[str, Any]:
    """Load serving YAML config with optional CFIP_SERVING_CONFIG and device overrides."""
    config_path = os.environ.get("CFIP_SERVING_CONFIG", DEFAULT_SERVING_CONFIG)
    config = load_yaml(config_path)
    device_override = os.environ.get("CFIP_SERVING_DEVICE")
    if device_override:
        config["device"] = device_override
    return config


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    """Load models once at startup and hold them on app.state."""
    if getattr(app_instance.state, "models", None) is None:
        try:
            config = _load_serving_config()
            app_instance.state.models = load_models(config)
            app_instance.state.load_error = None
        except Exception as exc:
            LOGGER.exception("Failed to load serving models at startup")
            app_instance.state.models = None
            app_instance.state.load_error = str(exc)
    yield
    app_instance.state.models = None


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(title="CFIP Serving API", version="0.1.0", lifespan=lifespan)

    @application.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled error during request processing")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Internal server error"}},
        )

    application.include_router(meta.router)
    application.include_router(analyze.router)
    return application


app = create_app()
