"""Decision engine for normalizing Gemini VLM verification results."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

from app.schemas.verification import OcrStatus, VerificationDecision
from app.services.document_type_service import (
    CANONICAL_UNKNOWN,
    normalize_document_type,
)
from app.services.gemini_service import GeminiVerificationResult
from app.services.ocr_service import validate_category_keywords


_ALLOWED_DECISIONS = frozenset(
    {
        VerificationDecision.MATCH,
        VerificationDecision.MISMATCH,
        VerificationDecision.REVIEW_REQUIRED,
    }
)
_CANONICAL_OVERRIDE_CONFIDENCE_THRESHOLD = 0.70


@dataclass(frozen=True)
class DecisionOutcome:
    """Final safe verification decision produced by the decision engine."""

    decision: VerificationDecision
    confidence: Optional[float] = None
    detected_document_type: Optional[str] = None
    reason: str = ""


def _is_valid_confidence(value: Optional[float]) -> bool:
    """Return True if value is a finite float in the closed interval [0.0, 1.0]."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and 0.0 <= numeric <= 1.0


def evaluate_verification(
    gemini_result: Optional[GeminiVerificationResult],
    ocr_status: Optional[OcrStatus] = None,
    description: Optional[str] = None,
    matched_keywords: Optional[Dict[str, List[str]]] = None,
) -> DecisionOutcome:
    """Evaluate a Gemini VLM result into MATCH, MISMATCH, or REVIEW_REQUIRED.

    Note: Decisions reflect only whether document content appears to match the
    supplied description. This service does not verify document authenticity or
    identity ownership.
    """
    if gemini_result is None or not isinstance(gemini_result, GeminiVerificationResult):
        return DecisionOutcome(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=None,
            reason="Verification result is missing or invalid; manual review is required.",
        )

    if gemini_result.error_code:
        safe_reason = (gemini_result.reason or "").strip() or (
            "Verification service encountered an issue; manual review is required."
        )
        return DecisionOutcome(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=None,
            reason=safe_reason,
        )

    decision = gemini_result.decision
    if decision not in _ALLOWED_DECISIONS:
        return DecisionOutcome(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=None,
            reason="Verification returned an unrecognized decision; manual review is required.",
        )

    confidence: Optional[float] = None
    if gemini_result.confidence is not None:
        if not _is_valid_confidence(gemini_result.confidence):
            return DecisionOutcome(
                decision=VerificationDecision.REVIEW_REQUIRED,
                confidence=None,
                detected_document_type=None,
                reason="Verification returned an invalid confidence score; manual review is required.",
            )
        confidence = round(float(gemini_result.confidence), 4)

    safe_reason = (gemini_result.reason or "").strip()
    if not safe_reason:
        safe_reason = f"Verification completed with decision {decision.value}."

    if decision == VerificationDecision.REVIEW_REQUIRED:
        if (
            description is not None
            and confidence is not None
            and confidence >= _CANONICAL_OVERRIDE_CONFIDENCE_THRESHOLD
        ):
            expected_canonical = normalize_document_type(description)
            detected_canonical = normalize_document_type(gemini_result.detected_document_type)
            if (
                expected_canonical != CANONICAL_UNKNOWN
                and detected_canonical != CANONICAL_UNKNOWN
                and expected_canonical == detected_canonical
            ):
                return DecisionOutcome(
                    decision=VerificationDecision.MATCH,
                    confidence=confidence,
                    detected_document_type=gemini_result.detected_document_type,
                    reason=(
                        f"Detected document type ({detected_canonical}) matches the requested "
                        f"document type ({expected_canonical})."
                    ),
                )
        return DecisionOutcome(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=confidence,
            detected_document_type=gemini_result.detected_document_type,
            reason=safe_reason,
        )

    if confidence is None:
        return DecisionOutcome(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=gemini_result.detected_document_type,
            reason="Verification confidence is missing; manual review is required.",
        )

    # Note: OCR failure alone does not expose text or override an explicit VLM error check,
    # since the VLM still inspects the document image directly.
    _ = ocr_status

    # Canonical semantic document-type comparison when a description is supplied.
    if description is not None:
        expected_canonical = normalize_document_type(description)
        detected_canonical = normalize_document_type(gemini_result.detected_document_type)

        if expected_canonical == CANONICAL_UNKNOWN or detected_canonical == CANONICAL_UNKNOWN:
            return DecisionOutcome(
                decision=VerificationDecision.REVIEW_REQUIRED,
                confidence=confidence,
                detected_document_type=gemini_result.detected_document_type,
                reason=(
                    "Document description or detected document type is ambiguous or unrecognized; "
                    "manual review is required."
                ),
            )

        if expected_canonical == detected_canonical:
            if matched_keywords is not None:
                kw_ok, _auth, _doc, missing = validate_category_keywords(
                    expected_canonical, matched_keywords
                )
                if not kw_ok:
                    return DecisionOutcome(
                        decision=VerificationDecision.REVIEW_REQUIRED,
                        confidence=confidence,
                        detected_document_type=gemini_result.detected_document_type,
                        reason=(
                            f"OCR evidence is incomplete for {expected_canonical} "
                            f"(missing: {', '.join(missing)}); manual review is required."
                        ),
                    )
            match_reason = (
                safe_reason
                if decision == VerificationDecision.MATCH
                else (
                    f"Detected document type ({detected_canonical}) matches the requested "
                    f"document type ({expected_canonical})."
                )
            )
            return DecisionOutcome(
                decision=VerificationDecision.MATCH,
                confidence=confidence,
                detected_document_type=gemini_result.detected_document_type,
                reason=match_reason,
            )

        mismatch_reason = (
            safe_reason
            if decision == VerificationDecision.MISMATCH
            else (
                f"Detected document type ({detected_canonical}) does not match the requested "
                f"document type ({expected_canonical})."
            )
        )
        return DecisionOutcome(
            decision=VerificationDecision.MISMATCH,
            confidence=confidence,
            detected_document_type=gemini_result.detected_document_type,
            reason=mismatch_reason,
        )

    return DecisionOutcome(
        decision=decision,
        confidence=confidence,
        detected_document_type=gemini_result.detected_document_type,
        reason=safe_reason,
    )
