"""Document verification route for description-based matching."""

import asyncio
import logging
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image

from app.config import get_settings
from app.schemas.verification import (
    ErrorResponse,
    NameVerificationResponse,
    NameVerificationStatus,
    OcrStatus,
    VerificationDecision,
    VerificationResponse,
)
from app.services.decision_service import evaluate_verification
from app.services.document_type_service import (
    CANONICAL_AADHAAR_CARD,
    CANONICAL_DRIVING_LICENCE,
    CANONICAL_PAN_CARD,
    CANONICAL_PASSPORT,
    CANONICAL_VOTER_ID,
    normalize_document_type,
)
from app.services.file_service import temporary_upload_file
from app.services.name_service import compare_names
from app.services.pdf_service import load_image, pdf_to_images
from app.validators.file_validator import validate_upload


logger = logging.getLogger(__name__)
router = APIRouter(tags=["Verification"])

_NAME_REQUIRED_CANONICAL_TYPES = frozenset(
    {
        CANONICAL_PAN_CARD,
        CANONICAL_AADHAAR_CARD,
        CANONICAL_VOTER_ID,
        CANONICAL_DRIVING_LICENCE,
        CANONICAL_PASSPORT,
    }
)


def _close_images(images: List[Image.Image]) -> None:
    """Safely close all PIL image resources."""
    for img in images:
        try:
            img.close()
        except Exception:
            pass


@router.post(
    "/verify-document",
    response_model=VerificationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid, empty, or corrupted file"},
        413: {"model": ErrorResponse, "description": "File exceeds maximum allowed size"},
        415: {"model": ErrorResponse, "description": "Unsupported file format or MIME type"},
    },
    summary="Verify an uploaded document against a natural-language description",
)
async def verify_document(
    request: Request,
    description: str = Form(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural-language description of the expected document.",
    ),
    cardholder_name: Optional[str] = Form(
        default=None,
        max_length=120,
        description=(
            "Expected cardholder name. Required for PAN, Aadhaar, Voter ID, "
            "Driving Licence, and Passport; optional for certificates."
        ),
    ),
    file: UploadFile = File(
        ...,
        description="Document file in PDF, JPG, JPEG, or PNG format.",
    ),
) -> VerificationResponse:
    """Validate, render, OCR, and compare an uploaded document against a description.

    Note: This endpoint checks only whether the document content appears to match
    the supplied description. It does not verify authenticity or ownership.
    """
    settings = get_settings()
    ocr_service = getattr(request.app.state, "ocr_service", None)
    vlm_service = getattr(request.app.state, "vlm_service", None)

    validated = await validate_upload(
        file=file,
        max_file_size_bytes=settings.max_file_size_bytes,
    )

    cleaned_description = description.strip()
    if len(cleaned_description) < 3:
        return VerificationResponse(
            filename=validated.safe_filename,
            description=cleaned_description,
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=None,
            ocr_status=OcrStatus.EMPTY,
            reason="Document description is too short; manual review is required.",
        )

    cleaned_name = cardholder_name.strip() if cardholder_name is not None else ""
    expected_canonical = normalize_document_type(cleaned_description)
    if expected_canonical in _NAME_REQUIRED_CANONICAL_TYPES and len(cleaned_name) < 2:
        raise HTTPException(
            status_code=422,
            detail=(
                "cardholder_name is required (at least 2 characters) for "
                f"{expected_canonical} verification."
            ),
        )

    images: List[Image.Image] = []
    try:
        with temporary_upload_file(
            upload_dir=settings.upload_dir,
            extension=validated.extension,
            content=validated.content,
        ) as temp_path:
            if validated.is_pdf:
                images = pdf_to_images(
                    pdf_path=temp_path,
                    max_pages=settings.max_pdf_pages,
                    dpi=settings.pdf_render_dpi,
                )
            else:
                images = [load_image(temp_path)]

        if ocr_service is None:
            ocr_status = OcrStatus.FAILED
            extracted_text = ""
        else:
            ocr_result = await asyncio.to_thread(ocr_service.extract_text, images)
            ocr_status = ocr_result.status
            extracted_text = ocr_result.extracted_text if ocr_status == OcrStatus.SUCCESS else ""

        if vlm_service is None:
            outcome = evaluate_verification(gemini_result=None, ocr_status=ocr_status)
            logger.info(
                "Verification completed: ocr=%s decision=%s (vlm_unavailable)",
                ocr_status.value,
                outcome.decision.value,
            )
            return VerificationResponse(
                filename=validated.safe_filename,
                description=cleaned_description,
                decision=outcome.decision,
                confidence=outcome.confidence,
                detected_document_type=outcome.detected_document_type,
                ocr_status=ocr_status,
                reason=outcome.reason,
            )

        vlm_result = await vlm_service.verify_document(
            document_images=images,
            extracted_text=extracted_text,
            description=cleaned_description,
            matched_keywords=getattr(ocr_result, "matched_keywords", None) if ocr_service is not None else None,
        )
        outcome = evaluate_verification(
            gemini_result=vlm_result,
            ocr_status=ocr_status,
            description=cleaned_description,
            matched_keywords=getattr(ocr_result, "matched_keywords", None) if ocr_service is not None else None,
        )

        name_verification: Optional[NameVerificationResponse] = None
        if cleaned_name:
            name_cmp = compare_names(
                expected_name=cleaned_name,
                extracted_name=getattr(vlm_result, "extracted_name", None),
            )
            name_verification = NameVerificationResponse(
                status=NameVerificationStatus(name_cmp.status.value),
                reason=name_cmp.reason,
                confidence=name_cmp.confidence,
            )

        logger.info(
            "Verification completed: ocr=%s decision=%s name_status=%s",
            ocr_status.value,
            outcome.decision.value,
            name_verification.status.value if name_verification else "not_provided",
        )

        return VerificationResponse(
            filename=validated.safe_filename,
            description=cleaned_description,
            decision=outcome.decision,
            confidence=outcome.confidence,
            detected_document_type=outcome.detected_document_type,
            ocr_status=ocr_status,
            reason=outcome.reason,
            name_verification=name_verification,
        )
    finally:
        _close_images(images)
