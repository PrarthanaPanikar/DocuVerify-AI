"""Shared pytest fixtures and synthetic document generators."""

from io import BytesIO
from typing import Optional

import pymupdf
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.verification import OcrStatus, VerificationDecision
from app.services.gemini_service import GeminiVerificationResult
from app.services.ocr_service import OcrResult


class FakeOcrService:
    """Deterministic mock for EasyOCR-based OcrService."""

    def __init__(
        self,
        result: Optional[OcrResult] = None,
        available: bool = True,
        loaded: bool = False,
    ):
        self._result = result or OcrResult(
            status=OcrStatus.SUCCESS,
            extracted_text="Synthetic OCR text",
        )
        self._available = available
        self.is_loaded = loaded

    def is_available(self) -> bool:
        return self._available

    def extract_text(self, images) -> OcrResult:
        return self._result


class FakeGeminiService:
    """Deterministic mock for GeminiService."""

    def __init__(
        self,
        result: Optional[GeminiVerificationResult] = None,
        configured: bool = True,
        model: str = "gemini-2.5-flash",
    ):
        self._result = result or GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.95,
            detected_document_type="aadhaar",
            reason="Document matches the supplied description.",
        )
        self.is_configured = configured
        self.model = model
        self.calls = []

    async def verify_document(
        self,
        document_images,
        extracted_text,
        description,
        matched_keywords=None,
    ) -> GeminiVerificationResult:
        self.calls.append(
            {
                "num_images": len(document_images),
                "extracted_text": extracted_text,
                "description": description,
            }
        )
        return self._result


def make_png_bytes(width: int = 200, height: int = 120) -> bytes:
    """Generate a valid in-memory PNG image."""
    buf = BytesIO()
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_jpeg_bytes(width: int = 200, height: int = 120) -> bytes:
    """Generate a valid in-memory JPEG image."""
    buf = BytesIO()
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    img.save(buf, format="JPEG")
    return buf.getvalue()


def make_pdf_bytes(num_pages: int = 1) -> bytes:
    """Generate a valid in-memory PDF with the requested number of pages."""
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page(width=400, height=300)
        page.insert_text((40, 60), f"Synthetic Test Page {idx + 1}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def client():
    """FastAPI TestClient with lazy lifespan startup (no OCR weights, no Gemini calls)."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
