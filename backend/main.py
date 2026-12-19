"""FastAPI application entry point and API route registration."""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.config import ConfigurationError, settings
from backend.llm_service import LLMConfigurationError, get_provider_status

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ProviderStatus(BaseModel):
    """Non-sensitive status summary for the configured LLM provider."""

    active_provider: str
    supported: bool
    configured: bool
    api_key_set: bool
    model_set: bool
    model: str | None = None


class HealthResponse(BaseModel):
    """Response schema for the GET /health endpoint."""

    status: str
    app: str
    version: str
    environment: str
    provider: ProviderStatus


def _register_exception_handlers(app: FastAPI) -> None:
    """Register global JSON exception handlers for consistent error responses."""

    @app.exception_handler(LLMConfigurationError)
    async def handle_llm_config_error(
        _request: Request, exc: LLMConfigurationError
    ) -> JSONResponse:
        logger.warning("LLM configuration error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ConfigurationError)
    async def handle_config_error(_request: Request, exc: ConfigurationError) -> JSONResponse:
        logger.error("Application configuration error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Backend API for StudyMate AI (Phase 1 foundation).",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    _register_exception_handlers(application)

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Check backend health and provider configuration status",
    )
    async def health_check() -> dict[str, Any]:
        """Return API health metadata and non-sensitive LLM provider readiness."""
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
            "provider": get_provider_status(settings),
        }

    return application


app: FastAPI = create_app()
