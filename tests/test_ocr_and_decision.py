"""Unit tests for EasyOCR service, GeminiService, and decision engine."""

import asyncio
import json
from unittest.mock import MagicMock

from PIL import Image
import pytest

from app.schemas.verification import OcrStatus, VerificationDecision
from app.services.decision_service import evaluate_verification
from app.services.gemini_service import (
    GeminiService,
    GeminiVerificationResult,
    parse_gemini_response,
)
from app.services.ocr_service import OcrService


# ---------------------------------------------------------------------------
# OcrService (mocked EasyOCR Reader)
# ---------------------------------------------------------------------------


def test_ocr_service_multiple_pages_preserves_boundaries():
    reader = MagicMock()
    reader.readtext.side_effect = [["Page one text"], ["Page two text"]]
    service = OcrService(languages="en", gpu=False, max_ocr_text_chars=500, reader=reader)

    images = [Image.new("RGB", (40, 20)), Image.new("RGB", (40, 20))]
    result = service.extract_text(images)

    assert result.status == OcrStatus.SUCCESS
    assert "--- Page 1 ---" in result.extracted_text
    assert "Page one text" in result.extracted_text
    assert "--- Page 2 ---" in result.extracted_text
    assert "Page two text" in result.extracted_text
    assert result.error_code is None
    assert reader.readtext.call_count == 2


def test_ocr_service_empty_and_whitespace_text():
    reader = MagicMock()
    reader.readtext.side_effect = [[], ["   "]]
    service = OcrService(reader=reader)

    result = service.extract_text([Image.new("RGB", (40, 20)), Image.new("RGB", (40, 20))])

    assert result.status == OcrStatus.EMPTY
    assert result.extracted_text == ""
    assert result.error_code is None


def test_ocr_service_handles_reader_exception():
    reader = MagicMock()
    reader.readtext.side_effect = RuntimeError("ocr boom")
    service = OcrService(reader=reader)

    result = service.extract_text([Image.new("RGB", (40, 20))])

    assert result.status == OcrStatus.FAILED
    assert result.error_code == "OCR_ERROR"
    assert result.extracted_text == ""


def test_ocr_service_truncates_to_max_chars():
    reader = MagicMock()
    reader.readtext.return_value = ["A" * 200]
    service = OcrService(max_ocr_text_chars=50, reader=reader)

    result = service.extract_text([Image.new("RGB", (40, 20))])

    assert result.status == OcrStatus.SUCCESS
    assert len(result.extracted_text) == 50


def test_ocr_service_empty_and_invalid_image_inputs():
    reader = MagicMock()
    service = OcrService(reader=reader)

    empty_res = service.extract_text([])
    assert empty_res.status == OcrStatus.EMPTY

    invalid_res = service.extract_text(["not-an-image"])  # type: ignore[list-item]
    assert invalid_res.status == OcrStatus.FAILED
    assert invalid_res.error_code == "INVALID_IMAGE"


# ---------------------------------------------------------------------------
# GeminiService (mocked client & JSON parser)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "confidence", "doc_type", "reason"),
    [
        ("MATCH", 0.96, "aadhaar", "Document matches description."),
        ("MISMATCH", 0.89, "pan", "Document does not match description."),
        ("REVIEW_REQUIRED", 0.42, "unknown", "Image is blurry."),
    ],
)
def test_parse_gemini_response_valid_decisions(decision, confidence, doc_type, reason):
    payload = json.dumps(
        {
            "decision": decision,
            "confidence": confidence,
            "detected_document_type": doc_type,
            "reason": reason,
        }
    )
    result = parse_gemini_response(payload)

    assert result.decision == VerificationDecision(decision)
    assert result.confidence == confidence
    assert result.detected_document_type == doc_type
    assert result.reason == reason
    assert result.error_code is None


def test_parse_gemini_response_invalid_json_and_schema():
    res_empty = parse_gemini_response("")
    assert res_empty.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_empty.error_code == "EMPTY_RESPONSE"

    res_bad_json = parse_gemini_response("not valid json")
    assert res_bad_json.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_bad_json.error_code == "INVALID_JSON"

    res_bad_decision = parse_gemini_response(
        json.dumps({"decision": "MAYBE", "confidence": 0.5, "reason": "unclear"})
    )
    assert res_bad_decision.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_bad_decision.error_code == "VALIDATION_ERROR"

    res_bad_conf = parse_gemini_response(
        json.dumps({"decision": "MATCH", "confidence": 1.5, "reason": "out of range"})
    )
    assert res_bad_conf.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_bad_conf.error_code == "VALIDATION_ERROR"


def test_gemini_service_not_configured_returns_review_required():
    service = GeminiService(api_key=None)
    result = asyncio.run(
        service.verify_document([Image.new("RGB", (10, 10))], "text", "Aadhaar card")
    )
    assert result.decision == VerificationDecision.REVIEW_REQUIRED
    assert result.error_code == "NOT_CONFIGURED"


def test_gemini_service_with_mock_client_match():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps(
        {
            "decision": "MATCH",
            "confidence": 0.93,
            "detected_document_type": "pan",
            "reason": "Matches PAN card description.",
        }
    )
    mock_client.models.generate_content.return_value = mock_response

    service = GeminiService(api_key=None, client=mock_client)
    result = asyncio.run(
        service.verify_document([Image.new("RGB", (10, 10))], "INCOME TAX", "PAN card")
    )
    assert result.decision == VerificationDecision.MATCH
    assert result.confidence == 0.93
    assert result.detected_document_type == "pan"
    assert mock_client.models.generate_content.call_count == 1


# ---------------------------------------------------------------------------
# Decision Engine
# ---------------------------------------------------------------------------


def test_decision_engine_decisions_and_fallbacks():
    match_out = evaluate_verification(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.92,
            detected_document_type="aadhaar",
            reason="Matches description.",
        ),
        OcrStatus.SUCCESS,
    )
    assert match_out.decision == VerificationDecision.MATCH
    assert match_out.confidence == 0.92

    mismatch_out = evaluate_verification(
        GeminiVerificationResult(
            decision=VerificationDecision.MISMATCH,
            confidence=0.87,
            detected_document_type="pan",
            reason="Wrong document.",
        ),
        OcrStatus.SUCCESS,
    )
    assert mismatch_out.decision == VerificationDecision.MISMATCH

    review_out = evaluate_verification(
        GeminiVerificationResult(
            decision=VerificationDecision.REVIEW_REQUIRED,
            confidence=0.40,
            detected_document_type="unknown",
            reason="Unreadable.",
        ),
        OcrStatus.EMPTY,
    )
    assert review_out.decision == VerificationDecision.REVIEW_REQUIRED

    missing_out = evaluate_verification(None)
    assert missing_out.decision == VerificationDecision.REVIEW_REQUIRED

    error_out = evaluate_verification(
        GeminiVerificationResult(
            decision=VerificationDecision.MATCH,
            confidence=0.99,
            reason="API failed.",
            error_code="API_ERROR",
        )
    )
    assert error_out.decision == VerificationDecision.REVIEW_REQUIRED
    assert error_out.confidence is None

    invalid_conf = GeminiVerificationResult.model_construct(
        decision=VerificationDecision.MATCH,
        confidence=1.5,
        detected_document_type="pan",
        reason="Invalid confidence.",
        error_code=None,
    )
    assert evaluate_verification(invalid_conf).decision == VerificationDecision.REVIEW_REQUIRED


# ---------------------------------------------------------------------------
# OllamaVLMService (mocked HTTP transport)
# ---------------------------------------------------------------------------


def test_ollama_service_unavailable_and_model_missing():
    import httpx
    from app.services.ollama_service import OllamaVLMService

    img = Image.new("RGB", (20, 20), (240, 240, 240))

    def fail_conn(_req):
        raise httpx.ConnectError("refused")

    client_unavail = httpx.AsyncClient(transport=httpx.MockTransport(fail_conn))
    res_unavail = asyncio.run(
        OllamaVLMService(client=client_unavail).verify_document([img], "ocr", "Aadhaar card")
    )
    assert res_unavail.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_unavail.error_code == "OLLAMA_UNAVAILABLE"

    client_404 = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(404, json={"error": "model not found"})
        )
    )
    res_404 = asyncio.run(
        OllamaVLMService(client=client_404).verify_document([img], "ocr", "Aadhaar card")
    )
    assert res_404.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_404.error_code == "MODEL_NOT_FOUND"
    assert "gemini" not in res_404.reason.lower()

    client_bad_json = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"message": {"content": "not-json"}})
        )
    )
    res_bad_json = asyncio.run(
        OllamaVLMService(client=client_bad_json).verify_document([img], "ocr", "Aadhaar card")
    )
    assert res_bad_json.decision == VerificationDecision.REVIEW_REQUIRED
    assert res_bad_json.error_code == "INVALID_JSON"
    assert "gemini" not in res_bad_json.reason.lower()


def test_ollama_pan_and_aadhaar_classification_regression():
    """Verify prompt carries distinctive PAN/Aadhaar cues and responses parse cleanly."""
    import httpx
    from app.services.ollama_service import OllamaVLMService

    img = Image.new("RGB", (20, 20), (240, 240, 240))
    captured_prompts = []

    def pan_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_prompts.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "decision": "MATCH",
                            "confidence": 0.94,
                            "detected_document_type": "PAN Card",
                            "reason": "Document contains Income Tax Department and Permanent Account Number Card.",
                        }
                    )
                }
            },
        )

    pan_client = httpx.AsyncClient(transport=httpx.MockTransport(pan_handler))
    pan_res = asyncio.run(
        OllamaVLMService(client=pan_client).verify_document(
            [img],
            "INCOME TAX DEPARTMENT\nGOVT OF INDIA\nPermanent Account Number Card",
            "PAN CARD",
        )
    )
    assert pan_res.decision == VerificationDecision.MATCH
    assert pan_res.detected_document_type == "PAN Card"
    assert "Permanent Account Number" in captured_prompts[0]
    assert "Government of India" in captured_prompts[0]

    def aadhaar_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "decision": "MATCH",
                            "confidence": 0.93,
                            "detected_document_type": "Aadhaar Card",
                            "reason": "Document contains UIDAI and Aadhaar indicators.",
                        }
                    )
                }
            },
        )

    aadhaar_client = httpx.AsyncClient(transport=httpx.MockTransport(aadhaar_handler))
    aadhaar_res = asyncio.run(
        OllamaVLMService(client=aadhaar_client).verify_document(
            [img],
            "UNIQUE IDENTIFICATION AUTHORITY OF INDIA\nAadhaar",
            "Aadhaar Card",
        )
    )
    assert aadhaar_res.decision == VerificationDecision.MATCH
    assert aadhaar_res.detected_document_type == "Aadhaar Card"


# ---------------------------------------------------------------------------
# Document-type normalization & canonical comparison regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "detected_type", "vlm_decision", "expected_decision"),
    [
        ("PAN", "Permanent Account Number Card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("PAN CARD", "pan", VerificationDecision.MATCH, VerificationDecision.MATCH),
        ("PAN CARD", "pancard", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("PAN CARD", "permanant account number card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("PAN  -  Card!", "pam card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("AADHAAR", "Adhaar", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("AADHAAR CARD", "UIDAI Card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Aadhaar Card", "Unique Identification Authority of India card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Voter ID Card", "Elector Photo Identity Card", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("EPIC", "voter id", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Indian Driving Licence", "Driving License", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("DL", "Driving Licence", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Voter ID", "PAN Card", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Indian Driving Licence", "Aadhaar Card", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Indian Driving Licence", "Voter ID", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("PAN CARD", "Aadhaar Card", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Caste Certificate", "Caste Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "Scheduled Caste Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "Scheduled Tribe Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "OBC Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "General Category Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "Unreserved Category Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "Other Backward Classes Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Cast Certificate", "Community Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Income Certificate", "Income Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Incom Certificate", "Annual Income Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Caste Certificate", "Income Certificate", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Income Certificate", "Caste Certificate", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Income Certificate", "Scheduled Caste Certificate", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Income Certificate", "OBC Certificate", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("Domicile Certificate", "Residence Certificate", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Birth Certificate", "Certificate of Birth", VerificationDecision.MISMATCH, VerificationDecision.MATCH),
        ("Aadhaar Card", "PAN Card", VerificationDecision.MATCH, VerificationDecision.MISMATCH),
        ("PAN or Aadhaar card", "PAN Card", VerificationDecision.MATCH, VerificationDecision.REVIEW_REQUIRED),
        ("Library Membership Card", "Some Random Certificate", VerificationDecision.MATCH, VerificationDecision.REVIEW_REQUIRED),
    ],
)
def test_canonical_document_type_matching(
    description,
    detected_type,
    vlm_decision,
    expected_decision,
):
    """Decision engine compares canonical document types instead of raw strings."""
    res = GeminiVerificationResult(
        decision=vlm_decision,
        confidence=0.92,
        detected_document_type=detected_type,
        reason="Test VLM output.",
    )
    outcome = evaluate_verification(res, OcrStatus.SUCCESS, description=description)
    assert outcome.decision == expected_decision


def test_review_required_canonical_override_rules():
    """Raw REVIEW_REQUIRED resolves to MATCH only on high-conf identical known canonical types."""
    # High confidence + identical canonical types -> MATCH
    same_res = GeminiVerificationResult(
        decision=VerificationDecision.REVIEW_REQUIRED,
        confidence=0.98,
        detected_document_type="Scheduled Caste Certificate",
        reason="Raw model marked review required.",
    )
    assert (
        evaluate_verification(same_res, OcrStatus.SUCCESS, description="Caste Certificate").decision
        == VerificationDecision.MATCH
    )

    # High confidence + different canonical types -> stays REVIEW_REQUIRED (never forced to MISMATCH)
    diff_res = GeminiVerificationResult(
        decision=VerificationDecision.REVIEW_REQUIRED,
        confidence=0.98,
        detected_document_type="Scheduled Caste Certificate",
        reason="Raw model marked review required.",
    )
    assert (
        evaluate_verification(diff_res, OcrStatus.SUCCESS, description="Income Certificate").decision
        == VerificationDecision.REVIEW_REQUIRED
    )

    # Unknown detected type -> stays REVIEW_REQUIRED
    unknown_res = GeminiVerificationResult(
        decision=VerificationDecision.REVIEW_REQUIRED,
        confidence=0.98,
        detected_document_type="Mystery Document",
        reason="Unknown document.",
    )
    assert (
        evaluate_verification(unknown_res, OcrStatus.SUCCESS, description="Caste Certificate").decision
        == VerificationDecision.REVIEW_REQUIRED
    )

    # Error code present -> stays REVIEW_REQUIRED even with high confidence
    err_res = GeminiVerificationResult(
        decision=VerificationDecision.REVIEW_REQUIRED,
        confidence=0.98,
        detected_document_type="Scheduled Caste Certificate",
        reason="Service error.",
        error_code="API_ERROR",
    )
    assert (
        evaluate_verification(err_res, OcrStatus.SUCCESS, description="Caste Certificate").decision
        == VerificationDecision.REVIEW_REQUIRED
    )

    # Low confidence -> stays REVIEW_REQUIRED
    low_conf = GeminiVerificationResult(
        decision=VerificationDecision.REVIEW_REQUIRED,
        confidence=0.50,
        detected_document_type="Scheduled Caste Certificate",
        reason="Low confidence.",
    )
    assert (
        evaluate_verification(low_conf, OcrStatus.SUCCESS, description="Caste Certificate").decision
        == VerificationDecision.REVIEW_REQUIRED
    )


# ---------------------------------------------------------------------------
# Ollama _parse_vlm_response & request-options regression tests
# ---------------------------------------------------------------------------


def test_ollama_parse_vlm_response_edge_cases():
    """Verify overlong reason truncation, truncated JSON, missing fields, and bad confidence."""
    from app.services.ollama_service import _parse_vlm_response

    # Valid Aadhaar response
    ok_aadhaar = _parse_vlm_response(
        json.dumps(
            {
                "decision": "MATCH",
                "confidence": 0.91,
                "detected_document_type": "Aadhaar Card",
                "reason": "Shows UIDAI and Aadhaar indicators.",
            }
        ),
        done_reason="stop",
    )
    assert ok_aadhaar.decision == VerificationDecision.MATCH
    assert ok_aadhaar.detected_document_type == "Aadhaar Card"

    # Valid PAN response
    ok_pan = _parse_vlm_response(
        json.dumps(
            {
                "decision": "MATCH",
                "confidence": 0.95,
                "detected_document_type": "PAN Card",
                "reason": "Shows Income Tax Department and Permanent Account Number.",
            }
        ),
        done_reason="stop",
    )
    assert ok_pan.decision == VerificationDecision.MATCH
    assert ok_pan.detected_document_type == "PAN Card"

    # Overlong reason (>500 chars) on otherwise valid JSON is truncated safely
    long_reason = "Valid PAN document. " * 40
    overlong_res = _parse_vlm_response(
        json.dumps(
            {
                "decision": "MATCH",
                "confidence": 0.88,
                "detected_document_type": "PAN Card",
                "reason": long_reason,
            }
        ),
        done_reason="stop",
    )
    assert overlong_res.decision == VerificationDecision.MATCH
    assert len(overlong_res.reason) <= 500
    assert overlong_res.reason.endswith("...")

    # Truncated JSON (done_reason == "length") returns REVIEW_REQUIRED safely
    trunc_res = _parse_vlm_response(
        '{"decision": "MATCH", "confidence": 0.9, "detected_document_type": "Aadhaar Card", "reason": "The doc',
        done_reason="length",
    )
    assert trunc_res.decision == VerificationDecision.REVIEW_REQUIRED
    assert trunc_res.error_code == "TRUNCATED_RESPONSE"

    # Invalid JSON returns REVIEW_REQUIRED
    invalid_res = _parse_vlm_response("{not valid json", done_reason="stop")
    assert invalid_res.decision == VerificationDecision.REVIEW_REQUIRED
    assert invalid_res.error_code == "INVALID_JSON"

    # Missing required field returns REVIEW_REQUIRED
    missing_res = _parse_vlm_response(
        json.dumps({"decision": "MATCH", "confidence": 0.9}),
        done_reason="stop",
    )
    assert missing_res.decision == VerificationDecision.REVIEW_REQUIRED
    assert missing_res.error_code == "VALIDATION_ERROR"

    # Invalid confidence value returns REVIEW_REQUIRED
    bad_conf_res = _parse_vlm_response(
        json.dumps(
            {
                "decision": "MATCH",
                "confidence": 1.7,
                "detected_document_type": "Aadhaar Card",
                "reason": "Out of range.",
            }
        ),
        done_reason="stop",
    )
    assert bad_conf_res.decision == VerificationDecision.REVIEW_REQUIRED
    assert bad_conf_res.error_code == "VALIDATION_ERROR"


def test_ollama_request_uses_strict_schema_and_token_limit():
    """Ensure Ollama /api/chat payload uses JSON Schema format and num_predict=256."""
    import httpx
    from app.services.ollama_service import OllamaVLMService

    captured = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured.update(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "done_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "decision": "MATCH",
                            "confidence": 0.9,
                            "detected_document_type": "Aadhaar Card",
                            "reason": "Matches Aadhaar description.",
                        }
                    )
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(
        OllamaVLMService(client=client).verify_document(
            [Image.new("RGB", (20, 20))], "UIDAI Aadhaar", "Aadhaar Card"
        )
    )
    assert res.decision == VerificationDecision.MATCH
    assert captured["options"]["temperature"] == 0.0
    assert captured["options"]["num_predict"] == 256
    assert captured["keep_alive"] == "30m"
    assert isinstance(captured["format"], dict)
    assert captured["format"]["type"] == "object"
    assert "no more than 25 words" in captured["messages"][0]["content"]


def test_ollama_image_resize_and_config_defaults():
    """Oversized images are downscaled proportionally while normal images are unchanged."""
    from app.config import Settings
    from app.services.ollama_service import _resize_image_if_oversized

    large = Image.new("RGB", (3200, 1600), (255, 255, 255))
    resized_large = _resize_image_if_oversized(large, max_dim=1280)
    assert resized_large.size == (1280, 640)

    normal = Image.new("RGB", (800, 500), (255, 255, 255))
    resized_normal = _resize_image_if_oversized(normal, max_dim=1280)
    assert resized_normal.size == (800, 500)

    settings = Settings(_env_file=None)
    assert settings.ollama_model == "qwen3-vl:2b-instruct"
    assert settings.ollama_keep_alive == "30m"
    assert settings.ollama_timeout_seconds == 90.0
    assert settings.ollama_max_image_dim == 1280


def test_ollama_driving_licence_prompt_and_layouts():
    """Verify DL prompt is colour-independent and handles older/newer state layouts."""
    import httpx
    from app.services.ollama_service import OllamaVLMService

    captured_prompts = []

    def dl_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_prompts.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "done_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "decision": "MATCH",
                            "confidence": 0.92,
                            "detected_document_type": "Driving Licence",
                            "reason": "Shows Driving Licence, Motor Vehicles Act, and DL No.",
                        }
                    )
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(dl_handler))
    svc = OllamaVLMService(client=client)

    # Older orange-background synthetic layout
    orange_img = Image.new("RGB", (60, 40), (255, 165, 80))
    res_orange = asyncio.run(
        svc.verify_document(
            [orange_img],
            "STATE TRANSPORT AUTHORITY\nDRIVING LICENCE\nDL No: MH01 20120001234\nClass of Vehicle: LMV",
            "Driving Licence",
        )
    )
    assert res_orange.decision == VerificationDecision.MATCH
    assert res_orange.detected_document_type == "Driving Licence"

    # Newer white smart-card synthetic layout
    white_img = Image.new("RGB", (60, 40), (250, 250, 250))
    res_white = asyncio.run(
        svc.verify_document(
            [white_img],
            "INDIAN UNION DRIVING LICENCE\nFORM 7\nMOTOR VEHICLES ACT\nDL No: DL04 20230005678\nCOV: MCWG, LMV",
            "Indian Driving License",
        )
    )
    assert res_white.decision == VerificationDecision.MATCH
    assert res_white.detected_document_type == "Driving Licence"

    # Prompt must explicitly forbid colour-only classification and include key indicators
    prompt = " ".join(captured_prompts[0].split())
    assert "background colour" in prompt
    assert "State Transport Authority" in prompt
    assert "Motor Vehicles Act" in prompt
    assert "Class of Vehicle" in prompt
    assert "DL No." in prompt


def test_extract_document_keywords_all_categories():
    """Verify document-specific keyword extraction across supported Indian documents."""
    from app.services.ocr_service import extract_document_keywords

    # Reference PAN (has both Income Tax Department and Government of India)
    ref_pan = "INCOME TAX DEPARTMENT  GOVT. OF INDIA  Permanent Account Number  PAN CARD"
    ref_kw = extract_document_keywords(ref_pan)["PAN_CARD"]
    assert "Income Tax Department" in ref_kw
    assert "Government of India" in ref_kw
    assert "Permanent Account Number" in ref_kw

    # Synthetic fake PAN (missing Income Tax Department and Government of India)
    fake_pan = "PAN CARD  Permanent Account Number  ABCDE1234F"
    fake_kw = extract_document_keywords(fake_pan)["PAN_CARD"]
    assert "Income Tax Department" not in fake_kw
    assert "Government of India" not in fake_kw

    # Aadhaar, Voter ID, Driving Licence, Certificates
    assert "UIDAI" in extract_document_keywords("Government of India UIDAI Aadhaar")["AADHAAR_CARD"]
    assert "EPIC" in extract_document_keywords("Election Commission of India EPIC Voter ID")["VOTER_ID"]
    assert "RTO" in extract_document_keywords("State Motor Driving License DL No. RTO Valid Till")["DRIVING_LICENCE"]
    assert "Caste Certificate" in extract_document_keywords("Government of Odisha Scheduled Caste Certificate Tahasildar Digitally Signed")["CASTE_CERTIFICATE"]
    assert "Annual Income" in extract_document_keywords("Income Certificate Annual Income Tehsildar")["INCOME_CERTIFICATE"]
    assert "Nativity Certificate" in extract_document_keywords("Domicile Certificate Nativity Certificate Issuing Authority")["DOMICILE_CERTIFICATE"]
    assert "Municipal Corporation" in extract_document_keywords("Birth Certificate Registrar of Births and Deaths Registration Number Municipal Corporation")["BIRTH_CERTIFICATE"]


def test_deterministic_keyword_validation_all_categories():
    """Backend decision logic enforces authority + document evidence across all 8 categories."""
    from app.services.ocr_service import extract_document_keywords

    # Fake PAN (heading only, no Income Tax Department) -> REVIEW_REQUIRED
    fake_pan_kw = extract_document_keywords("PAN CARD Permanent Account Number")
    fake_pan_res = GeminiVerificationResult(
        decision=VerificationDecision.MATCH,
        confidence=0.95,
        detected_document_type="PAN Card",
        reason="Test VLM output.",
    )
    assert (
        evaluate_verification(
            fake_pan_res, OcrStatus.SUCCESS, description="PAN Card", matched_keywords=fake_pan_kw
        ).decision
        == VerificationDecision.REVIEW_REQUIRED
    )

    # Real PAN with OCR noise (INCOME TAK DEPARTMENT, GOVT; OF INDLA) -> MATCH
    noisy_pan_kw = extract_document_keywords(
        "INCOME TAK DEPARTMENT GOVT; OF INDLA Permanent Account Number"
    )
    assert (
        evaluate_verification(
            fake_pan_res, OcrStatus.SUCCESS, description="PAN Card", matched_keywords=noisy_pan_kw
        ).decision
        == VerificationDecision.MATCH
    )

    # Generic 'Government of India' alone -> never MATCH for any category
    goi_kw = extract_document_keywords("Government of India")
    assert (
        evaluate_verification(
            fake_pan_res, OcrStatus.SUCCESS, description="PAN Card", matched_keywords=goi_kw
        ).decision
        == VerificationDecision.REVIEW_REQUIRED
    )
    aadhaar_res = GeminiVerificationResult(
        decision=VerificationDecision.MATCH,
        confidence=0.95,
        detected_document_type="Aadhaar Card",
        reason="Test VLM output.",
    )
    assert (
        evaluate_verification(
            aadhaar_res, OcrStatus.SUCCESS, description="Aadhaar Card", matched_keywords=goi_kw
        ).decision
        == VerificationDecision.REVIEW_REQUIRED
    )

    # Aadhaar with UIDAI OCR noise -> MATCH
    uidai_kw = extract_document_keywords("U1DAI Aadhaar")
    assert (
        evaluate_verification(
            aadhaar_res, OcrStatus.SUCCESS, description="Aadhaar Card", matched_keywords=uidai_kw
        ).decision
        == VerificationDecision.MATCH
    )


@pytest.mark.parametrize(
    "obc_text",
    [
        "GOVERNMENT OF ODISHA\nOffice of the Tahasildar\nFORM OF CERTIFICATE TO BE PRODUCED BY OTHER BACKWARD CLASSES",
        "Government of Odisha\nTahasildar\nOther Backward Classes Certificate",
        "Government of Maharashtra\nTehsildar\nOBC Certificate",
        "Government of Odisha\nTahasildar\nO.B.C. Certificate",
        "Government of Odisha\nTahasildar\nSEBC Certificate",
        "Government of Odisha\nTahasildar\nSocially and Educationally Backward Classes",
        "Government of India\nTehsildar\nNon-Creamy Layer Certificate",
        "Government of Odisha\nTahasildar\nScheduled Caste Certificate",
        "Government of Odisha\nTahasildar\nScheduled Tribe Certificate",
        "GOVERNMENT OF UNION TERRITORY OF JAMMU AND KASHMIR\nOFFICE OF THE TEHSILDAR HAVELI\nGENERAL CASTE CERTEICATE",
        "Government of Jammu and Kashmir\nTehsildar\nGeneral Category Certificate",
        "Government of Maharashtra\nTehsildar\nUnreserved Category Certificate",
    ],
)
def test_obc_and_caste_certificate_ocr_variations(obc_text):
    """All OBC/SC/ST/SEBC/NCL certificate OCR variations validate as CASTE_CERTIFICATE."""
    from app.services.ocr_service import extract_document_keywords

    kw = extract_document_keywords(obc_text)
    assert "CASTE_CERTIFICATE" in kw
    vlm_res = GeminiVerificationResult(
        decision=VerificationDecision.MATCH,
        confidence=0.95,
        detected_document_type="Caste Certificate",
        reason="Matches Caste Certificate.",
    )
    outcome = evaluate_verification(
        vlm_res,
        OcrStatus.SUCCESS,
        description="Caste Certificate",
        matched_keywords=kw,
    )
    assert outcome.decision == VerificationDecision.MATCH
    # Unrelated description (Income Certificate) must NOT match
    assert (
        evaluate_verification(
            vlm_res,
            OcrStatus.SUCCESS,
            description="Income Certificate",
            matched_keywords=kw,
        ).decision
        == VerificationDecision.MISMATCH
    )
