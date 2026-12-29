"""FastAPI application entry point for NIC Document Verification API."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.routes import health_router, verify_router
from app.services.ollama_service import OllamaVLMService
from app.services.ocr_service import OcrService
from app.services.pdf_service import PdfProcessingError
from app.validators.file_validator import FileValidationError


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize EasyOCR and local Ollama VLM services on startup (lazy, no downloads)."""
    settings = get_settings()
    _configure_logging(settings.log_level)

    ocr_service = OcrService(
        languages=settings.easyocr_languages,
        gpu=settings.easyocr_gpu,
        max_ocr_text_chars=settings.max_ocr_text_chars,
    )

    vlm_service = OllamaVLMService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        keep_alive=settings.ollama_keep_alive,
        max_image_dim=settings.ollama_max_image_dim,
        max_ocr_text_chars=settings.max_ocr_text_chars,
    )

    app.state.ocr_service = ocr_service
    app.state.vlm_service = vlm_service
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Document verification REST API using EasyOCR text extraction "
            "and local Ollama VLM multimodal description matching."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(FileValidationError)
    async def handle_file_validation_error(
        _request: Request, exc: FileValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @app.exception_handler(PdfProcessingError)
    async def handle_pdf_processing_error(
        _request: Request, exc: PdfProcessingError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    app.include_router(health_router)
    app.include_router(verify_router)

    return app


app = create_app()
