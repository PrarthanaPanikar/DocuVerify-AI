"""API tests for description-based document verification and health routes."""

from app.config import get_settings
from app.schemas.verification import OcrStatus, VerificationDecision
from app.services.gemini_service import GeminiVerificationResult
from app.services.ocr_service import OcrResult
from tests.conftest import (
    FakeGeminiService,
    FakeOcrService,
    make_jpeg_bytes,
    make_pdf_bytes,
    make_png_bytes,
)


def test_health_and_root_endpoints(client):
    """Health endpoint reports EasyOCR and Gemini config without loading weights."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"healthy", "degraded"}
    assert data["ocr_available"] is True
    assert data["ocr_engine"] == "easyocr"
    assert "vlm_available" in data
    assert data["vlm_model"] == "qwen3-vl:2b-instruct"
    assert set(data["supported_upload_types"]) == {"pdf", "jpg", "jpeg", "png"}
    assert client.app.state.ocr_service.is_loaded is False

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["health_url"] == "/health"
    assert root_resp.json()["docs_url"] == "/docs"


def test_verify_document_match_pdf(client):
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(
            status=OcrStatus.SUCCESS,
            extracted_text="SECRET_PII_123456789012",
            matched_keywords={"AADHAAR_CARD": ["UIDAI", "Aadhaar"]},
        )
    )
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.95,
            detected_document_type="aadhaar",
            reason="Document matches the supplied description.",
        )
    )

    resp = client.post(
        "/verify-document",
        data={"description": "Indian Aadhaar card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("aadhaar.pdf", make_pdf_bytes(1), "application/pdf")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "aadhaar.pdf"
    assert data["description"] == "Indian Aadhaar card"
    assert data["decision"] == "MATCH"
    assert data["confidence"] == 0.95
    assert data["detected_document_type"] == "aadhaar"
    assert data["ocr_status"] == "success"
    assert "extracted_text" not in data
    assert "SECRET_PII_123456789012" not in str(data)


def test_verify_document_mismatch_image(client):
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(status=OcrStatus.SUCCESS, extracted_text="PAN CARD TEXT")
    )
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MISMATCH,
            confidence=0.91,
            detected_document_type="pan",
            reason="Uploaded document appears to be a PAN card, not an Aadhaar card.",
        )
    )

    resp = client.post(
        "/verify-document",
        data={"description": "Indian Aadhaar card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("doc.jpg", make_jpeg_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] == "MISMATCH"
    assert data["detected_document_type"] == "pan"
    assert data["confidence"] == 0.91


def test_verify_document_review_required(client):
    client.app.state.ocr_service = FakeOcrService(OcrResult(status=OcrStatus.EMPTY))
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=0.35,
            detected_document_type="unknown",
            reason="Document image is blurry and unreadable.",
        )
    )

    resp = client.post(
        "/verify-document",
        data={"description": "Voter ID card", "cardholder_name": "Priya Sharma"},
        files={"file": ("blurry.png", make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] == "REVIEW_REQUIRED"
    assert data["ocr_status"] == "empty"


def test_verify_document_ocr_failure_returns_review_required(client):
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(status=OcrStatus.FAILED, error_code="OCR_ERROR")
    )
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=0.3,
            detected_document_type=None,
            reason="Manual review is required.",
        )
    )

    resp = client.post(
        "/verify-document",
        data={"description": "PAN card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("pan.png", make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ocr_status"] == "failed"
    assert data["decision"] == "REVIEW_REQUIRED"


def test_verify_document_gemini_unavailable_returns_review_required(client):
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(status=OcrStatus.SUCCESS, extracted_text="Some text")
    )
    client.app.state.vlm_service = None

    resp = client.post(
        "/verify-document",
        data={"description": "PAN card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("pan.png", make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "REVIEW_REQUIRED"


def test_verify_document_invalid_file_type_rejected(client):
    resp = client.post(
        "/verify-document",
        data={"description": "Aadhaar card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert resp.status_code == 415
    assert resp.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_verify_document_missing_description_rejected(client):
    resp = client.post(
        "/verify-document",
        files={"file": ("doc.png", make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 422


def test_verify_document_missing_file_rejected(client):
    resp = client.post(
        "/verify-document",
        data={"description": "Aadhaar card", "cardholder_name": "Rahul Kumar"},
    )
    assert resp.status_code == 422


def test_verify_document_corrupted_pdf_rejected(client):
    corrupted_pdf = b"%PDF-1.4\nThis is not a valid PDF"
    resp = client.post(
        "/verify-document",
        data={"description": "Aadhaar card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("broken.pdf", corrupted_pdf, "application/pdf")},
    )
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "CORRUPTED_PDF"


def test_pdf_page_limit_enforced_and_temp_files_cleaned(client):
    settings = get_settings()
    too_many_pages = settings.max_pdf_pages + 1

    resp = client.post(
        "/verify-document",
        data={"description": "Aadhaar card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("large.pdf", make_pdf_bytes(too_many_pages), "application/pdf")},
    )
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "PDF_PAGE_LIMIT_EXCEEDED"

    tmp_dir = settings.upload_dir / "tmp"
    if tmp_dir.exists():
        assert list(tmp_dir.iterdir()) == []


def test_filename_independence_match_mismatch_review(client):
    """Random or misleading filenames must not prevent content-based decisions."""
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(
            status=OcrStatus.SUCCESS,
            extracted_text="INCOME TAX DEPARTMENT PAN",
            matched_keywords={"PAN_CARD": ["Government of India", "Income Tax Department", "PAN"]},
        )
    )
    fake_match = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.95,
            detected_document_type="PAN Card",
            reason="The document content matches the supplied description.",
        )
    )
    client.app.state.vlm_service = fake_match
    r1 = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("random_x9z.png", make_png_bytes(), "image/png")},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["filename"] == "random_x9z.png"
    assert d1["decision"] == "MATCH"
    assert "random_x9z.png" not in fake_match.calls[0]["description"]

    client.app.state.ocr_service = FakeOcrService(
        OcrResult(status=OcrStatus.SUCCESS, extracted_text="UNIQUE IDENTIFICATION AUTHORITY")
    )
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MISMATCH,
            confidence=0.92,
            detected_document_type="Aadhaar Card",
            reason="Uploaded document appears to be Aadhaar, not PAN Card.",
        )
    )
    r2 = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("totally_unrelated_123.png", make_png_bytes(), "image/png")},
    )
    assert r2.status_code == 200
    assert r2.json()["decision"] == "MISMATCH"

    client.app.state.ocr_service = FakeOcrService(OcrResult(status=OcrStatus.EMPTY))
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=None,
            detected_document_type=None,
            reason="Document could not be identified confidently.",
        )
    )
    r3 = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("unknown_document.png", make_png_bytes(), "image/png")},
    )
    assert r3.status_code == 200
    assert r3.json()["decision"] == "REVIEW_REQUIRED"


def test_openapi_verification_response_examples(client):
    """Swagger OpenAPI schema exposes MATCH and REVIEW_REQUIRED examples."""
    openapi = client.get("/openapi.json").json()
    schema = openapi["components"]["schemas"]["VerificationResponse"]
    examples = schema.get("examples", [])
    assert len(examples) >= 2
    decisions = {ex["decision"] for ex in examples}
    assert "MATCH" in decisions
    assert "REVIEW_REQUIRED" in decisions
    match_ex = next(ex for ex in examples if ex["decision"] == "MATCH")
    assert match_ex["filename"] == "sample_pan_card.png"
    assert match_ex["detected_document_type"] == "PAN Card"


def test_caste_certificate_fixtures_canonical_matching(client):
    """All three caste certificate fixtures match 'Caste Certificate' and mismatch 'Income Certificate'."""
    from pathlib import Path
    import pytest

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    cases = [
        ("sc_certificate_odisha.png", "Scheduled Caste Certificate"),
        ("general_caste_certificate_jk.png", "General Category Certificate"),
        ("obc_certificate.png", "OBC Certificate"),
    ]

    for filename, detected_label in cases:
        fixture_path = fixtures_dir / filename
        if not fixture_path.exists():
            pytest.skip(f"Fixture not present in this workspace: {fixture_path}")

        file_bytes = fixture_path.read_bytes()
        client.app.state.ocr_service = FakeOcrService(
            OcrResult(status=OcrStatus.SUCCESS, extracted_text=detected_label)
        )
        client.app.state.vlm_service = FakeGeminiService(
            GeminiVerificationResult(
                decision=VerificationDecision.REVIEW_REQUIRED,
                confidence=0.95,
                detected_document_type=detected_label,
                reason="Synthetic fixture classification.",
            )
        )

        # Positive match against 'Caste Certificate' (canonical CASTE_CERTIFICATE)
        r_match = client.post(
            "/verify-document",
            data={"description": "Caste Certificate"},
            files={"file": (filename, file_bytes, "image/png")},
        )
        assert r_match.status_code == 200
        assert r_match.json()["decision"] == "MATCH"

        # Cross-category mismatch against 'Income Certificate' (canonical INCOME_CERTIFICATE)
        client.app.state.vlm_service = FakeGeminiService(
            GeminiVerificationResult(
                decision=VerificationDecision.MISMATCH,
                confidence=0.95,
                detected_document_type=detected_label,
                reason="Detected caste certificate, not income certificate.",
            )
        )
        r_mismatch = client.post(
            "/verify-document",
            data={"description": "Income Certificate"},
            files={"file": (filename, file_bytes, "image/png")},
        )
        assert r_mismatch.status_code == 200
        assert r_mismatch.json()["decision"] == "MISMATCH"


def test_cardholder_name_api_verification_and_conditional_requirements(client):
    """Stage 3: name_verification stays independent from document-type decision."""
    client.app.state.ocr_service = FakeOcrService(
        OcrResult(
            status=OcrStatus.SUCCESS,
            extracted_text="SYNTHETIC OCR",
            matched_keywords={"PAN_CARD": ["Government of India", "Income Tax Department", "PAN"]},
        )
    )

    # 1. Correct doc type + different case name -> MATCH / MATCH
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.95,
            detected_document_type="PAN Card",
            extracted_name="RAHUL KUMAR",
            reason="Matches PAN Card.",
        )
    )
    r1 = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "rahul kumar"},
        files={"file": ("doc.png", make_png_bytes(), "image/png")},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["decision"] == "MATCH"
    assert d1["name_verification"]["status"] == "MATCH"
    assert "RAHUL KUMAR" not in str(d1["name_verification"])

    # 2. Correct doc type + different name -> doc MATCH, name MISMATCH (independent!)
    r2 = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "Suresh Kumar"},
        files={"file": ("doc.png", make_png_bytes(), "image/png")},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["decision"] == "MATCH"
    assert d2["name_verification"]["status"] == "MISMATCH"

    # 3. Missing cardholder_name for ID cards -> HTTP 422
    for doc_desc in ("PAN Card", "Aadhaar Card", "Voter ID", "Driving Licence", "Passport"):
        r_missing = client.post(
            "/verify-document",
            data={"description": doc_desc},
            files={"file": ("doc.png", make_png_bytes(), "image/png")},
        )
        assert r_missing.status_code == 422, f"Expected 422 for {doc_desc}"

    # 4. Unreadable extracted_name -> name REVIEW_REQUIRED
    client.app.state.vlm_service = FakeGeminiService(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.90,
            detected_document_type="PAN Card",
            extracted_name=None,
            reason="Matches PAN Card.",
        )
    )
    r_null = client.post(
        "/verify-document",
        data={"description": "PAN Card", "cardholder_name": "Rahul Kumar"},
        files={"file": ("doc.png", make_png_bytes(), "image/png")},
    )
    assert r_null.status_code == 200
    assert r_null.json()["name_verification"]["status"] == "REVIEW_REQUIRED"
