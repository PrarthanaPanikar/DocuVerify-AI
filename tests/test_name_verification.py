"""Unit tests for conservative, case-insensitive cardholder name matching."""

import pytest

from app.services.name_service import (
    NameVerificationStatus,
    compare_names,
    normalize_name,
)


@pytest.mark.parametrize(
    ("expected", "extracted", "expected_status"),
    [
        # Case-insensitive exact matches
        ("Rahul Kumar", "Rahul Kumar", NameVerificationStatus.MATCH),
        ("Rahul Kumar", "RAHUL KUMAR", NameVerificationStatus.MATCH),
        ("RAHUL KUMAR", "rahul kumar", NameVerificationStatus.MATCH),
        ("Rahul Kumar", "rahul kumar", NameVerificationStatus.MATCH),
        # Whitespace & punctuation normalization
        ("  Rahul   Kumar  ", "Rahul Kumar", NameVerificationStatus.MATCH),
        ("Rahul-Kumar", "Rahul Kumar", NameVerificationStatus.MATCH),
        ("Rahul, Kumar.", "RAHUL KUMAR", NameVerificationStatus.MATCH),
        # Leading honorific stripping
        ("Shri Rahul Kumar", "Rahul Kumar", NameVerificationStatus.MATCH),
        ("Smt. Priya Sharma", "PRIYA SHARMA", NameVerificationStatus.MATCH),
        ("Dr. Amit Verma", "Amit Verma", NameVerificationStatus.MATCH),
        # Unicode diacritics normalization
        ("Rāhul Kumār", "Rahul Kumar", NameVerificationStatus.MATCH),
        # Complete token reordering (e.g., surname-first Driving Licence layout)
        ("Mohapatra Biswajit", "Biswajit Mohapatra", NameVerificationStatus.MATCH),
        ("Sharma Rahul Kumar", "RAHUL KUMAR SHARMA", NameVerificationStatus.MATCH),
        # Initials & ambiguous expansion -> REVIEW_REQUIRED
        ("R. Kumar", "Rahul Kumar", NameVerificationStatus.REVIEW_REQUIRED),
        ("R. K. Sharma", "Rahul Kumar Sharma", NameVerificationStatus.REVIEW_REQUIRED),
        # Minor OCR uncertainty -> REVIEW_REQUIRED (never auto-approve)
        ("Rahul Kumar", "Rahul Kummar", NameVerificationStatus.REVIEW_REQUIRED),
        ("Priya Sharma", "Priya Sharmma", NameVerificationStatus.REVIEW_REQUIRED),
        # Clearly different names -> MISMATCH
        ("Rahul Kumar", "Amit Sharma", NameVerificationStatus.MISMATCH),
        # Shared surname only (e.g., parent vs child) -> MISMATCH
        ("Rahul Kumar", "Suresh Kumar", NameVerificationStatus.MISMATCH),
        ("Priya Nair", "Anita Nair", NameVerificationStatus.MISMATCH),
        # Missing or unreadable names -> REVIEW_REQUIRED
        ("Rahul Kumar", None, NameVerificationStatus.REVIEW_REQUIRED),
        ("Rahul Kumar", "", NameVerificationStatus.REVIEW_REQUIRED),
        ("Rahul Kumar", "   ", NameVerificationStatus.REVIEW_REQUIRED),
        ("", "Rahul Kumar", NameVerificationStatus.REVIEW_REQUIRED),
        (None, "Rahul Kumar", NameVerificationStatus.REVIEW_REQUIRED),
    ],
)
def test_compare_names_rules(expected, extracted, expected_status):
    result = compare_names(expected, extracted)
    assert result.status == expected_status
    assert result.reason


def test_normalize_name_preserves_meaningful_tokens():
    assert normalize_name("  Shri   Rahul-Kumar  ") == "rahul kumar"
    assert normalize_name("Mr. Dr. Amit Verma") == "amit verma"
    assert normalize_name("Shri") == "shri"


# ---------------------------------------------------------------------------
# Stage 2: Mocked OllamaVLMService name extraction tests
# ---------------------------------------------------------------------------


def test_ollama_extracts_cardholder_name_and_preserves_compatibility():
    import asyncio
    import json
    import httpx
    from PIL import Image
    from app.schemas.verification import VerificationDecision
    from app.services.ollama_service import OllamaVLMService, _parse_vlm_response

    captured_prompts = []

    def handler(req: httpx.Request) -> httpx.Response:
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
                            "confidence": 0.94,
                            "detected_document_type": "PAN Card",
                            "extracted_name": "RAHUL KUMAR",
                            "reason": "Shows PAN Card indicators.",
                        }
                    )
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(
        OllamaVLMService(client=client).verify_document(
            [Image.new("RGB", (40, 20))],
            "INCOME TAX DEPARTMENT\nName: RAHUL KUMAR\nFather's Name: SURESH KUMAR",
            "PAN Card",
        )
    )
    assert res.decision == VerificationDecision.MATCH
    assert res.detected_document_type == "PAN Card"
    assert res.extracted_name == "RAHUL KUMAR"
    assert compare_names("Rahul Kumar", res.extracted_name).status == NameVerificationStatus.MATCH

    prompt = captured_prompts[0]
    assert "extracted_name" in prompt
    assert "Father's Name" in prompt
    assert "S/D/W of" in prompt
    assert "issuing officer" in prompt

    # Missing / null extracted_name
    null_res = _parse_vlm_response(
        json.dumps(
            {
                "decision": "REVIEW_REQUIRED",
                "confidence": 0.5,
                "detected_document_type": "Aadhaar Card",
                "extracted_name": None,
                "reason": "Name is unreadable.",
            }
        ),
        done_reason="stop",
    )
    assert null_res.extracted_name is None
    assert compare_names("Rahul Kumar", null_res.extracted_name).status == NameVerificationStatus.REVIEW_REQUIRED

    # Backward compatibility: legacy JSON omitting extracted_name still parses cleanly
    legacy_res = _parse_vlm_response(
        json.dumps(
            {
                "decision": "MATCH",
                "confidence": 0.92,
                "detected_document_type": "Voter ID",
                "reason": "Matches Voter ID.",
            }
        ),
        done_reason="stop",
    )
    assert legacy_res.decision == VerificationDecision.MATCH
    assert legacy_res.extracted_name is None

    # Invalid / incomplete JSON returns extracted_name=None and REVIEW_REQUIRED
    bad_res = _parse_vlm_response('{"decision": "MATCH", "extracted_name": "RAHUL', done_reason="length")
    assert bad_res.decision == VerificationDecision.REVIEW_REQUIRED
    assert bad_res.extracted_name is None
