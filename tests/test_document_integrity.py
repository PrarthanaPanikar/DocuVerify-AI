"""Synthetic unit tests for independent document integrity screening."""

from PIL import Image, ImageDraw, ImageFilter

from app.services.document_integrity_service import (
    IntegrityStatus,
    screen_document_integrity,
)


def _make_clean_synthetic_doc(bg=(240, 245, 255)) -> Image.Image:
    img = Image.new("RGB", (600, 380), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 590, 370], outline=(40, 60, 100), width=3)
    draw.text((30, 40), "SYNTHETIC DOCUMENT SAMPLE", fill=(10, 10, 10))
    draw.text((30, 90), "Name: TEST USER", fill=(10, 10, 10))
    draw.text((30, 140), "DOB: 01/01/1990", fill=(10, 10, 10))
    return img


def test_clean_synthetic_doc_no_obvious_issues():
    img = _make_clean_synthetic_doc()
    result = screen_document_integrity([img])
    assert result.status == IntegrityStatus.NO_OBVIOUS_ISSUES_DETECTED
    assert "does not prove" in result.reason.lower()


def test_different_layout_and_color_not_flagged_as_fraud():
    img = _make_clean_synthetic_doc(bg=(255, 210, 150))
    result = screen_document_integrity([img])
    assert result.status == IntegrityStatus.NO_OBVIOUS_ISSUES_DETECTED


def test_editing_software_metadata_flagged_as_suspicious():
    img = _make_clean_synthetic_doc()
    img.info["Software"] = "Adobe Photoshop 2026"
    result = screen_document_integrity([img])
    assert result.status == IntegrityStatus.SUSPICIOUS_INDICATORS
    assert any("editing_software_metadata" in i for i in result.indicators)
    assert "does not confirm fraud" in result.reason.lower()


def test_blurry_image_returns_review_required_not_fraud():
    img = _make_clean_synthetic_doc().filter(ImageFilter.GaussianBlur(radius=6))
    result = screen_document_integrity([img])
    assert result.status == IntegrityStatus.REVIEW_REQUIRED
    assert "overall_blur" in result.indicators


def test_low_resolution_image_returns_review_required():
    small = Image.new("RGB", (60, 40), (240, 240, 240))
    result = screen_document_integrity([small])
    assert result.status == IntegrityStatus.REVIEW_REQUIRED
    assert "low_resolution" in result.indicators


def test_empty_and_invalid_inputs_return_not_assessed():
    assert screen_document_integrity([]).status == IntegrityStatus.NOT_ASSESSED
    assert screen_document_integrity(None).status == IntegrityStatus.NOT_ASSESSED
    assert screen_document_integrity(["not-an-image"]).status == IntegrityStatus.NOT_ASSESSED  # type: ignore[list-item]
