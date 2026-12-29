"""OCR text extraction service powered by EasyOCR (CPU-only by default)."""

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import easyocr
import numpy as np
from PIL import Image, ImageOps

from app.schemas.verification import OcrStatus


logger = logging.getLogger(__name__)

# Document-specific indicator phrases used to assist local VLM classification.
# Matching these keywords NEVER proves document authenticity.
DOCUMENT_KEYWORD_PATTERNS: Dict[str, Tuple[Tuple[str, re.Pattern[str]], ...]] = {
    "PAN_CARD": (
        ("Government of India", re.compile(r"\b(?:government|govt)[.,;:]?\s+of\s+ind[il1]a\b", re.IGNORECASE)),
        ("Income Tax Department", re.compile(r"\bincome\s+ta[xk]\s+depa[rt]t?[mn]e?[mn]t\b", re.IGNORECASE)),
        ("Permanent Account Number", re.compile(r"\bp[a-z]{4,11}\s*accoun[a-z]*\b", re.IGNORECASE)),
        ("PAN", re.compile(r"\bpan(?:\s+card)?\b", re.IGNORECASE)),
    ),
    "AADHAAR_CARD": (
        ("Government of India", re.compile(r"\b(?:government|govt)[.,;:]?\s+of\s+ind[il1]a\b", re.IGNORECASE)),
        ("Unique Identification Authority of India", re.compile(r"\bunique\s+identification\s+authority\s+of\s+ind[il1]a\b", re.IGNORECASE)),
        ("UIDAI", re.compile(r"\bu[i1]d[a4][i1]\b", re.IGNORECASE)),
        ("Aadhaar", re.compile(r"\baadh?a+r\b", re.IGNORECASE)),
        ("Unique Identification Number", re.compile(r"\bunique\s+identification\s+number\b", re.IGNORECASE)),
        ("Aadhaar Number Pattern", re.compile(r"(?<![/\d-])\d{4}[ \t,]\d{4}[ \t,]\d{4}(?![/\d-])")),
    ),
    "VOTER_ID": (
        ("Election Commission of India", re.compile(r"\belect[il1]on\s+comm[i1]ss[i1]on\s+of\s+ind[il1]a\b", re.IGNORECASE)),
        ("Elector Photo Identity Card", re.compile(r"\belectors?\s+photo\s+identity\s+card\b", re.IGNORECASE)),
        ("EPIC", re.compile(r"\bepic\b", re.IGNORECASE)),
        ("Voter ID", re.compile(r"\bvoter\s+id\b", re.IGNORECASE)),
        ("EPIC Number Pattern", re.compile(r"\b[A-Z][A-Z0-9]{2}\d{7}\b")),
    ),
    "DRIVING_LICENCE": (
        ("The Union of India", re.compile(r"\b(?:the\s+)?union\s+of\s+ind[il1]a\b", re.IGNORECASE)),
        ("State Transport Department", re.compile(r"\bstate\s+transport\s+(?:department|authority)\b", re.IGNORECASE)),
        ("Regional Transport Office", re.compile(r"\bregional\s+transport\s+office\b", re.IGNORECASE)),
        ("RTO", re.compile(r"\brto\b", re.IGNORECASE)),
        ("State Motor Driving Licence", re.compile(r"\bstate\s+motor\s+driving\s+licen[cs]e\b", re.IGNORECASE)),
        ("Driving Licence", re.compile(r"\bdriving\s+licen[cs]e\b", re.IGNORECASE)),
        ("DL No.", re.compile(r"\bdl\s*no\.?\b", re.IGNORECASE)),
        ("Class of Vehicle", re.compile(r"\bclass\s+of\s+vehicles?\b", re.IGNORECASE)),
        ("Valid Till", re.compile(r"\bvalid\s+till\b", re.IGNORECASE)),
    ),
    "CASTE_CERTIFICATE": (
        ("Government of State", re.compile(r"\b(?:government|govt)[.,;:]?\s*of\s+(?!ind[il1]a\b)[a-z][a-z\s]{2,25}\b", re.IGNORECASE)),
        ("Tahasildar/Tehsildar", re.compile(r"\btah[ai]?s[i1l]ldar\b|\btehs[i1l]ldar\b", re.IGNORECASE)),
        ("Issuing Authority", re.compile(r"\bissu[il1]n[gq]\s*authority\b", re.IGNORECASE)),
        ("Caste Certificate", re.compile(r"\bcaste\s*cert[a-z]{3,6}cate\b", re.IGNORECASE)),
        ("General Caste Certificate", re.compile(r"\bgeneral\s*(?:caste|category)\s*cert[a-z]{3,6}cate\b|\bgeneral\s*caste\b|\bunreserved\s*category\s*cert[a-z]{3,6}cate\b", re.IGNORECASE)),
        ("Scheduled Caste Certificate", re.compile(r"\bscheduled\s*caste\s*cert[a-z]{3,6}cate\b", re.IGNORECASE)),
        ("Scheduled Tribe Certificate", re.compile(r"\bscheduled\s*tribe\s*cert[a-z]{3,6}cate\b", re.IGNORECASE)),
        ("OBC Certificate", re.compile(r"\bobc\s*cert[a-z]{3,6}cate\b|\bo\.?b\.?c\.?\b", re.IGNORECASE)),
        ("Other Backward Classes", re.compile(r"\bother\s*backwa[rt]d\s*class(?:es)?(?:\s*cert[a-z]{3,6}cate)?\b", re.IGNORECASE)),
        ("Backward Classes Certificate", re.compile(r"\bbackwa[rt]d\s*class(?:es)?\s*cert[a-z]{3,6}cate\b", re.IGNORECASE)),
        ("SEBC", re.compile(r"\bsebc(?:\s*cert[a-z]{3,6}cate)?\b|\bsocially\s+and\s+educationally\s+backwa[rt]d\s+class(?:es)?\b", re.IGNORECASE)),
        ("Non-Creamy Layer", re.compile(r"\bnon[-\s]*creamy\s*layer(?:\s*cert[a-z]{3,6}cate)?\b", re.IGNORECASE)),
        ("Community Certificate", re.compile(r"\bcommunity\s*cert[a-z]{3,6}cate\b|\bchasa\s*community\b", re.IGNORECASE)),
        ("Digitally Signed", re.compile(r"\bdigitally\s*signed\b", re.IGNORECASE)),
    ),
    "INCOME_CERTIFICATE": (
        ("Government of State", re.compile(r"\b(?:government|govt)[.,;:]?\s*of\s+(?!ind[il1]a\b)[a-z][a-z\s]{2,25}\b", re.IGNORECASE)),
        ("Tahasildar/Tehsildar", re.compile(r"\btah[ai]?s[i1l]ldar\b|\btehs[i1l]ldar\b", re.IGNORECASE)),
        ("Issuing Authority", re.compile(r"\bissu[il1]n[gq]\s*authority\b", re.IGNORECASE)),
        ("Income Certificate", re.compile(r"\bincome\s*certificate\b", re.IGNORECASE)),
        ("Annual Income", re.compile(r"\bannual\s*income\b", re.IGNORECASE)),
        ("Family Income", re.compile(r"\bfamily\s*income\b", re.IGNORECASE)),
    ),
    "DOMICILE_CERTIFICATE": (
        ("Government of State", re.compile(r"\b(?:government|govt)[.,;:]?\s*of\s+(?!ind[il1]a\b)[a-z][a-z\s]{2,25}\b", re.IGNORECASE)),
        ("Tahasildar/Tehsildar", re.compile(r"\btah[ai]?s[i1l]ldar\b|\btehs[i1l]ldar\b", re.IGNORECASE)),
        ("Issuing Authority", re.compile(r"\bissu[il1]n[gq]\s*authority\b", re.IGNORECASE)),
        ("Domicile Certificate", re.compile(r"\bdomicile\s*certificate\b", re.IGNORECASE)),
        ("Residence Certificate", re.compile(r"\bresiden(?:ce|tial)\s*certificate\b", re.IGNORECASE)),
        ("Nativity Certificate", re.compile(r"\bnativity\s*certificate\b", re.IGNORECASE)),
    ),
    "BIRTH_CERTIFICATE": (
        ("Government of State", re.compile(r"\b(?:government|govt)[.,;:]?\s+of\s+(?!ind[il1]a\b)[a-z][a-z\s]{2,25}\b", re.IGNORECASE)),
        ("Registrar of Births and Deaths", re.compile(r"\bregistrar\s+of\s+births\s+(?:and|&)\s+deaths\b", re.IGNORECASE)),
        ("Municipal Corporation", re.compile(r"\bmuni[cg]ipal\s+corporation\b", re.IGNORECASE)),
        ("Issuing Authority", re.compile(r"\bissuing\s+authority\b", re.IGNORECASE)),
        ("Birth Certificate", re.compile(r"\bbirth\s+certificate\b", re.IGNORECASE)),
        ("Registration Number", re.compile(r"\bregistration\s+(?:number|no\.?)\b", re.IGNORECASE)),
        ("Date of Birth", re.compile(r"\bdate\s+of\s+birth\b", re.IGNORECASE)),
        ("Date of Registration", re.compile(r"\bdate\s+of\s+registration\b", re.IGNORECASE)),
    ),
}

# Authority vs document-specific indicator sets for deterministic validation.
CATEGORY_EVIDENCE_SETS: Dict[str, Tuple[frozenset[str], frozenset[str]]] = {
    "PAN_CARD": (
        frozenset({"Government of India", "Income Tax Department"}),
        frozenset({"Permanent Account Number", "PAN"}),
    ),
    "AADHAAR_CARD": (
        frozenset({"Government of India", "Unique Identification Authority of India", "UIDAI"}),
        frozenset({"Aadhaar", "Unique Identification Number", "Aadhaar Number Pattern"}),
    ),
    "VOTER_ID": (
        frozenset({"Election Commission of India"}),
        frozenset({"Elector Photo Identity Card", "EPIC", "Voter ID", "EPIC Number Pattern"}),
    ),
    "DRIVING_LICENCE": (
        frozenset({"The Union of India", "State Transport Department", "Regional Transport Office", "RTO"}),
        frozenset({"State Motor Driving Licence", "Driving Licence", "DL No.", "Class of Vehicle", "Valid Till"}),
    ),
    "CASTE_CERTIFICATE": (
        frozenset({"Government of India", "Government of State", "Tahasildar/Tehsildar", "Issuing Authority"}),
        frozenset({
            "Caste Certificate",
            "General Caste Certificate",
            "Scheduled Caste Certificate",
            "Scheduled Tribe Certificate",
            "OBC Certificate",
            "Other Backward Classes",
            "Backward Classes Certificate",
            "SEBC",
            "Non-Creamy Layer",
            "Community Certificate",
        }),
    ),
    "INCOME_CERTIFICATE": (
        frozenset({"Government of India", "Government of State", "Tahasildar/Tehsildar", "Issuing Authority"}),
        frozenset({"Income Certificate", "Annual Income", "Family Income"}),
    ),
    "DOMICILE_CERTIFICATE": (
        frozenset({"Government of India", "Government of State", "Tahasildar/Tehsildar", "Issuing Authority"}),
        frozenset({"Domicile Certificate", "Residence Certificate", "Nativity Certificate"}),
    ),
    "BIRTH_CERTIFICATE": (
        frozenset({"Government of India", "Government of State", "Registrar of Births and Deaths", "Municipal Corporation", "Issuing Authority"}),
        frozenset({"Birth Certificate", "Registration Number", "Date of Birth", "Date of Registration"}),
    ),
}


def validate_category_keywords(
    canonical_type: str,
    matched_keywords: Dict[str, List[str]],
) -> Tuple[bool, List[str], List[str], List[str]]:
    """Validate that OCR keywords include both authority and document-specific evidence.

    Returns (passed, authority_hits, doc_hits, missing_reasons).
    Note: Does NOT prove document authenticity.
    """
    rule = CATEGORY_EVIDENCE_SETS.get(canonical_type)
    if rule is None:
        return (True, [], [], [])

    authority_set, doc_set = rule
    unique_hits = list(dict.fromkeys(matched_keywords.get(canonical_type, [])))
    auth_hits = [k for k in unique_hits if k in authority_set]
    doc_hits = [k for k in unique_hits if k in doc_set]
    missing: List[str] = []

    if canonical_type == "PAN_CARD":
        # PAN requires Income Tax Department specifically (not just Government of India).
        if "Income Tax Department" not in auth_hits:
            missing.append("Income Tax Department authority indicator")
    elif not auth_hits:
        missing.append("issuing authority indicator")

    if not doc_hits:
        missing.append("document-specific indicator")

    return (len(missing) == 0, auth_hits, doc_hits, missing)


def extract_document_keywords(raw_text: str) -> Dict[str, List[str]]:
    """Extract document-specific indicator keywords from OCR text (case/space tolerant)."""
    if not raw_text:
        return {}
    normalized = " ".join(raw_text.split())
    found: Dict[str, List[str]] = {}
    for doc_type, patterns in DOCUMENT_KEYWORD_PATTERNS.items():
        hits = [label for label, pat in patterns if pat.search(normalized)]
        if hits:
            found[doc_type] = hits
    return found


@dataclass(frozen=True)
class OcrResult:
    """Structured OCR outcome for internal use only.

    WARNING: ``extracted_text`` may contain sensitive PII and must never be
    logged or returned directly in public API responses.
    """

    status: OcrStatus
    extracted_text: str = ""
    matched_keywords: Dict[str, List[str]] = field(default_factory=dict)
    error_code: Optional[str] = None


def _parse_languages(languages: str | Sequence[str]) -> List[str]:
    """Normalize configured EasyOCR language list."""
    if isinstance(languages, str):
        parsed = [lang.strip() for lang in languages.split(",") if lang.strip()]
        return parsed or ["en"]
    parsed = [str(lang).strip() for lang in languages if str(lang).strip()]
    return parsed or ["en"]


def _pil_to_easyocr_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image into a contrast-enhanced RGB uint8 array for EasyOCR."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image instance.")
    oriented = ImageOps.exif_transpose(image)
    rgb_image = oriented if oriented.mode == "RGB" else oriented.convert("RGB")
    if rgb_image.width <= 0 or rgb_image.height <= 0:
        raise ValueError("Image dimensions must be positive.")

    arr = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


class OcrService:
    """EasyOCR-based text extraction service with lazy singleton Reader init."""

    def __init__(
        self,
        languages: str | Sequence[str] = "en",
        gpu: bool = False,
        max_ocr_text_chars: int = 8000,
        reader: Optional[Any] = None,
    ):
        self.languages = _parse_languages(languages)
        self.gpu = bool(gpu)
        self.max_ocr_text_chars = max(1, int(max_ocr_text_chars))
        self._reader: Optional[Any] = reader

    def load(self) -> None:
        """Initialize the EasyOCR Reader once and reuse it across requests."""
        if self._reader is not None:
            return
        logger.info(
            "Initializing EasyOCR Reader (languages=%s, gpu=%s).",
            ",".join(self.languages),
            self.gpu,
        )
        self._reader = easyocr.Reader(self.languages, gpu=self.gpu)

    def _get_reader(self) -> Any:
        if self._reader is None:
            self.load()
        return self._reader

    @property
    def is_loaded(self) -> bool:
        """Return True when the EasyOCR Reader instance is initialized."""
        return self._reader is not None

    def is_available(self) -> bool:
        """Return True if EasyOCR is installed and usable."""
        return self._reader is not None or hasattr(easyocr, "Reader")

    def extract_text(self, images: List[Image.Image]) -> OcrResult:
        """Extract and combine text across one or more PIL images using EasyOCR."""
        if not images:
            return OcrResult(status=OcrStatus.EMPTY)

        try:
            arrays = [_pil_to_easyocr_array(img) for img in images]
        except Exception as exc:
            logger.error("OCR image conversion failed (%s).", type(exc).__name__)
            return OcrResult(
                status=OcrStatus.FAILED,
                error_code="INVALID_IMAGE",
            )

        try:
            reader = self._get_reader()
        except Exception as exc:
            logger.error("EasyOCR Reader initialization failed (%s).", type(exc).__name__)
            return OcrResult(
                status=OcrStatus.FAILED,
                error_code="OCR_INIT_ERROR",
            )

        page_sections: List[str] = []
        try:
            for page_index, arr in enumerate(arrays, start=1):
                lines = reader.readtext(arr, detail=0, paragraph=True)
                page_text = "\n".join(
                    str(line).strip() for line in (lines or []) if str(line).strip()
                ).strip()
                if page_text:
                    page_sections.append(f"--- Page {page_index} ---\n{page_text}")
        except Exception as exc:
            logger.error("EasyOCR text extraction failed (%s).", type(exc).__name__)
            return OcrResult(
                status=OcrStatus.FAILED,
                error_code="OCR_ERROR",
            )

        combined_text = "\n\n".join(page_sections).strip()
        if not combined_text:
            return OcrResult(status=OcrStatus.EMPTY)

        if len(combined_text) > self.max_ocr_text_chars:
            combined_text = combined_text[: self.max_ocr_text_chars]

        return OcrResult(
            status=OcrStatus.SUCCESS,
            extracted_text=combined_text,
            matched_keywords=extract_document_keywords(combined_text),
        )
