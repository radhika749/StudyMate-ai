"""FastAPI application entry point and API route registration."""

import logging
from typing import Any

from fastapi import FastAPI, File, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.config import ConfigurationError, settings
from backend.document_processor import (
    MAX_UPLOAD_SIZE_BYTES,
    DocumentProcessingError,
    FileTooLargeError,
    process_uploaded_pdf,
)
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


class ExtractedPage(BaseModel):
    """Response schema representing text extracted from a single PDF page."""

    page_number: int
    text: str


class DocumentUploadResponse(BaseModel):
    """Response schema for the POST /documents/upload endpoint."""

    document_id: str
    filename: str
    total_pages: int
    extracted_text: str
    pages: list[ExtractedPage]
    extraction_status: str


async def _read_upload_with_limit(
    upload_file: UploadFile,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    chunk_size: int = 1024 * 1024,
) -> bytes:
    """Read an uploaded file in chunks and abort if it exceeds max_size_bytes."""
    buffer = bytearray()
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_size_bytes:
            max_mb = max_size_bytes / (1024 * 1024)
            raise FileTooLargeError(
                f"File size exceeds the maximum allowed limit of {max_mb:.0f} MB."
            )
    return bytes(buffer)


def _register_exception_handlers(app: FastAPI) -> None:
    """Register global JSON exception handlers for consistent error responses."""

    @app.exception_handler(DocumentProcessingError)
    async def handle_document_error(
        _request: Request, exc: DocumentProcessingError
    ) -> JSONResponse:
        logger.warning("Document processing error (%s): %s", exc.status_code, exc)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc)},
        )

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
        allow_methods=["GET", "POST"],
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

    @application.post(
        "/documents/upload",
        response_model=DocumentUploadResponse,
        status_code=status.HTTP_200_OK,
        tags=["Documents"],
        summary="Upload a PDF document and extract its text page by page",
    )
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        """Validate, extract text from, and store an uploaded PDF file."""
        try:
            file_bytes = await _read_upload_with_limit(
                file, max_size_bytes=MAX_UPLOAD_SIZE_BYTES
            )
            extracted = process_uploaded_pdf(
                filename=file.filename,
                file_bytes=file_bytes,
                content_type=file.content_type,
                upload_dir=settings.upload_dir,
            )
            logger.info(
                "Processed PDF document_id=%s filename=%r pages=%d status=%s",
                extracted.document_id,
                extracted.filename,
                extracted.total_pages,
                extracted.extraction_status,
            )
            return extracted.to_dict()
        finally:
            await file.close()

    return application


app: FastAPI = create_app()
