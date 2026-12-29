"""Independent, offline-first document authenticity verification service.

IMPORTANT:
- Only returns VERIFIED when a trusted cryptographic or authorized issuer
  verification mechanism has actually established authenticity.
- Never returns VERIFIED based on AI/VLM classification, OCR output, name
  matching, image quality, or integrity screening alone.
- Never scrapes government portals, invents issuer public keys, or transmits
  personal data to external services.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import pymupdf


class AuthenticityStatus(str, Enum):
    """Independent authenticity verification status."""

    VERIFIED = "VERIFIED"
    NOT_VERIFIED = "NOT_VERIFIED"
    VERIFICATION_UNAVAILABLE = "VERIFICATION_UNAVAILABLE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    INVALID_SIGNATURE = "INVALID_SIGNATURE"


@dataclass(frozen=True)
class AuthenticityAssessment:
    """Result returned by assess_document_authenticity()."""

    status: AuthenticityStatus
    method: str
    reason: str


def _detect_pdf_signature(content: bytes) -> Optional[bool]:
    """Detect whether a PDF contains any signature annotation/field.

    Note: Presence of a signature widget does NOT mean the signature is valid
    or issued by a trusted authority. Returns None if content cannot be parsed.
    """
    doc = None
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
        for page in doc:
            widgets = page.widgets()
            if not widgets:
                continue
            for widget in widgets:
                if widget.field_type == pymupdf.PDF_WIDGET_TYPE_SIGNATURE:
                    return True
        return False
    except Exception:
        return None
    finally:
        if doc is not None:
            doc.close()


def assess_document_authenticity(
    *,
    is_pdf: bool = False,
    content: Optional[bytes] = None,
    signature_verifier: Optional[Callable[[bytes], AuthenticityStatus]] = None,
    qr_payload: Optional[str] = None,
    trusted_qr_verifier: Optional[Callable[[str], AuthenticityStatus]] = None,
) -> AuthenticityAssessment:
    """Assess document authenticity using only trusted offline/configured mechanisms.

    By default (offline mode with no pinned issuer public keys or authorized
    issuer API configured), this service returns NOT_VERIFIED or
    VERIFICATION_UNAVAILABLE.
    """
    # 1. Optional injected trusted signature verifier (for tests / future PKI integration)
    if is_pdf and content:
        if signature_verifier is not None:
            status = signature_verifier(content)
            if status == AuthenticityStatus.VERIFIED:
                return AuthenticityAssessment(
                    status=AuthenticityStatus.VERIFIED,
                    method="trusted_pdf_signature",
                    reason="PDF digital signature was validated against a trusted issuer certificate.",
                )
            if status == AuthenticityStatus.INVALID_SIGNATURE:
                return AuthenticityAssessment(
                    status=AuthenticityStatus.INVALID_SIGNATURE,
                    method="trusted_pdf_signature",
                    reason="PDF digital signature validation failed.",
                )
            return AuthenticityAssessment(
                status=AuthenticityStatus.REVIEW_REQUIRED,
                method="trusted_pdf_signature",
                reason="PDF digital signature could not be conclusively verified; manual review is required.",
            )

        sig_present = _detect_pdf_signature(content)
        if sig_present is True:
            return AuthenticityAssessment(
                status=AuthenticityStatus.REVIEW_REQUIRED,
                method="pdf_signature_presence_only",
                reason=(
                    "A PDF signature field is present, but cryptographic certificate-chain "
                    "and revocation validation are not configured offline."
                ),
            )

    # 2. QR payload handling: never trust plain text or URLs without a trusted verifier
    if qr_payload:
        if trusted_qr_verifier is not None:
            qr_status = trusted_qr_verifier(qr_payload)
            if qr_status == AuthenticityStatus.VERIFIED:
                return AuthenticityAssessment(
                    status=AuthenticityStatus.VERIFIED,
                    method="trusted_signed_qr",
                    reason="Signed QR payload was verified against a trusted issuer key.",
                )
            if qr_status == AuthenticityStatus.INVALID_SIGNATURE:
                return AuthenticityAssessment(
                    status=AuthenticityStatus.INVALID_SIGNATURE,
                    method="trusted_signed_qr",
                    reason="Signed QR cryptographic signature is invalid.",
                )
            return AuthenticityAssessment(
                status=AuthenticityStatus.REVIEW_REQUIRED,
                method="trusted_signed_qr",
                reason="QR payload could not be verified against a trusted issuer key.",
            )

        return AuthenticityAssessment(
            status=AuthenticityStatus.NOT_VERIFIED,
            method="offline_only",
            reason=(
                "QR code text or URL cannot be treated as proof of authenticity without "
                "a pinned issuer public key or authorized verification service."
            ),
        )

    # 3. Default offline outcome
    if not content and not is_pdf:
        return AuthenticityAssessment(
            status=AuthenticityStatus.VERIFICATION_UNAVAILABLE,
            method="offline_only",
            reason="No document bytes or trusted issuer verification mechanism are available offline.",
        )

    return AuthenticityAssessment(
        status=AuthenticityStatus.NOT_VERIFIED,
        method="offline_only",
        reason="No trusted issuer verification or cryptographic signature validation was performed.",
    )
