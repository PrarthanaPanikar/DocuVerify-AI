"""Synthetic unit tests for independent document authenticity verification."""

import pymupdf

from app.services.authenticity_service import (
    AuthenticityStatus,
    assess_document_authenticity,
)


def _make_unsigned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 60), "Synthetic Unsigned PDF")
    data = doc.tobytes()
    doc.close()
    return data


def test_unsigned_pdf_returns_not_verified():
    result = assess_document_authenticity(is_pdf=True, content=_make_unsigned_pdf_bytes())
    assert result.status == AuthenticityStatus.NOT_VERIFIED
    assert result.method == "offline_only"


def test_no_content_returns_verification_unavailable():
    result = assess_document_authenticity(is_pdf=False, content=None)
    assert result.status == AuthenticityStatus.VERIFICATION_UNAVAILABLE


def test_pdf_signature_verifier_verified_only_when_trusted():
    pdf = _make_unsigned_pdf_bytes()
    ok = assess_document_authenticity(
        is_pdf=True,
        content=pdf,
        signature_verifier=lambda _b: AuthenticityStatus.VERIFIED,
    )
    assert ok.status == AuthenticityStatus.VERIFIED
    assert ok.method == "trusted_pdf_signature"


def test_pdf_signature_verifier_invalid_signature():
    pdf = _make_unsigned_pdf_bytes()
    bad = assess_document_authenticity(
        is_pdf=True,
        content=pdf,
        signature_verifier=lambda _b: AuthenticityStatus.INVALID_SIGNATURE,
    )
    assert bad.status == AuthenticityStatus.INVALID_SIGNATURE


def test_pdf_signature_verifier_unknown_cert_returns_review_required():
    pdf = _make_unsigned_pdf_bytes()
    unk = assess_document_authenticity(
        is_pdf=True,
        content=pdf,
        signature_verifier=lambda _b: AuthenticityStatus.REVIEW_REQUIRED,
    )
    assert unk.status == AuthenticityStatus.REVIEW_REQUIRED


def test_qr_plain_text_and_untrusted_url_are_never_verified():
    plain = assess_document_authenticity(qr_payload="NAME: TEST USER | ID: 0000")
    assert plain.status == AuthenticityStatus.NOT_VERIFIED

    url = assess_document_authenticity(qr_payload="https://example.invalid/verify/123")
    assert url.status == AuthenticityStatus.NOT_VERIFIED
    assert "cannot be treated as proof" in url.reason.lower()


def test_qr_with_trusted_verifier_invalid_and_verified():
    bad = assess_document_authenticity(
        qr_payload="signed-payload",
        trusted_qr_verifier=lambda _q: AuthenticityStatus.INVALID_SIGNATURE,
    )
    assert bad.status == AuthenticityStatus.INVALID_SIGNATURE

    good = assess_document_authenticity(
        qr_payload="signed-payload",
        trusted_qr_verifier=lambda _q: AuthenticityStatus.VERIFIED,
    )
    assert good.status == AuthenticityStatus.VERIFIED
    assert good.method == "trusted_signed_qr"
