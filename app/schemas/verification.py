"""Schemas for document verification, health check, and error responses."""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class VerificationDecision(str, Enum):
    """Final verification decision returned by the decision engine."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class OcrStatus(str, Enum):
    """Status of OCR text extraction."""

    SUCCESS = "success"
    EMPTY = "empty"
    FAILED = "failed"


class NameVerificationStatus(str, Enum):
    """Outcome of comparing an extracted cardholder name against user input."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class NameVerificationResponse(BaseModel):
    """Separate cardholder name verification outcome (no raw name exposed)."""

    status: NameVerificationStatus = Field(
        ..., description="Result of comparing cardholder_name against the document."
    )
    reason: str = Field(
        ..., description="Human-readable explanation for the name verification result."
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0) for the name comparison, if available.",
    )


class VerificationResponse(BaseModel):
    """Structured response from POST /verify-document.

    Note: Raw extracted OCR text is intentionally excluded from this public
    schema to avoid exposing sensitive PII.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "filename": "sample_pan_card.png",
                    "description": "An Indian PAN card containing the holder's name and PAN number.",
                    "decision": "MATCH",
                    "confidence": 0.95,
                    "detected_document_type": "PAN Card",
                    "ocr_status": "success",
                    "reason": "The document content matches the supplied description.",
                },
                {
                    "filename": "blurry_document.png",
                    "description": "An Indian Aadhaar card.",
                    "decision": "REVIEW_REQUIRED",
                    "confidence": None,
                    "detected_document_type": None,
                    "ocr_status": "empty",
                    "reason": "The uploaded image is unreadable or the local VLM service is unavailable; manual review is required.",
                },
            ]
        }
    )

    filename: str = Field(..., description="Sanitized original filename of the uploaded document.")
    description: str = Field(..., description="User-supplied description of the expected document.")
    decision: VerificationDecision = Field(
        ..., description="Final verification decision."
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0) reported by Gemini VLM, if available.",
    )
    detected_document_type: Optional[str] = Field(
        default=None,
        description="Document type label detected by Gemini VLM, if identified.",
    )
    ocr_status: OcrStatus = Field(
        ..., description="Outcome of OCR text extraction."
    )
    reason: str = Field(
        ..., description="Human-readable explanation for the verification decision."
    )
    name_verification: Optional[NameVerificationResponse] = Field(
        default=None,
        description="Independent cardholder name verification outcome, when evaluated.",
    )


class HealthResponse(BaseModel):
    """Response from GET /health."""

    status: str = Field(..., description="Overall service health status.")
    ocr_available: bool = Field(..., description="Whether the OCR engine (EasyOCR) is available.")
    ocr_engine: str = Field(..., description="Active OCR engine name.")
    vlm_available: bool = Field(
        ..., description="Whether the local Ollama VLM model is available."
    )
    vlm_model: str = Field(..., description="Configured local VLM model name.")
    supported_upload_types: List[str] = Field(
        default_factory=lambda: ["pdf", "jpg", "jpeg", "png"],
        description="Accepted upload file extensions.",
    )


class RootResponse(BaseModel):
    """Response from GET /."""

    service: str
    version: str
    status: str
    docs_url: str = "/docs"
    health_url: str = "/health"


class ErrorResponse(BaseModel):
    """Standard error payload."""

    detail: str
    error_code: Optional[str] = None
