"""Conservative, case-insensitive cardholder name normalization and comparison."""

from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
import re
import unicodedata
from typing import List, Optional, Tuple


class NameVerificationStatus(str, Enum):
    """Outcome of comparing an extracted cardholder name against user input."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True)
class NameComparisonResult:
    """Result returned by compare_names().

    Note: Does not store or expose the raw extracted name to minimize PII leakage.
    """

    status: NameVerificationStatus
    reason: str
    confidence: Optional[float] = None


_LEADING_HONORIFICS = frozenset(
    {
        "shri",
        "shree",
        "sri",
        "smt",
        "shrimati",
        "kumari",
        "km",
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "prof",
    }
)

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_HIGH_UNCERTAINTY_SIMILARITY = 0.85
_CLEAR_MISMATCH_SIMILARITY = 0.70


def normalize_name(raw_name: Optional[str]) -> str:
    """Normalize a name for case-insensitive conservative comparison.

    Steps:
    1. Apply Unicode NFKD normalization and strip combining diacritics.
    2. Convert to lowercase (case-insensitive matching).
    3. Replace punctuation and separators conservatively with spaces.
    4. Collapse repeated whitespace and trim leading/trailing spaces.
    5. Strip recognized honorifics only when they appear at the beginning.
    """
    if not raw_name or not isinstance(raw_name, str):
        return ""

    decomposed = unicodedata.normalize("NFKD", raw_name)
    without_diacritics = "".join(
        ch for ch in decomposed if not unicodedata.combining(ch)
    )
    lowered = without_diacritics.lower()
    cleaned = _PUNCT_RE.sub(" ", lowered)
    cleaned = cleaned.replace("_", " ")
    collapsed = _SPACE_RE.sub(" ", cleaned).strip()
    if not collapsed:
        return ""

    tokens = collapsed.split()
    while len(tokens) > 1 and tokens[0] in _LEADING_HONORIFICS:
        tokens.pop(0)

    return " ".join(tokens)


def _tokenize_name(normalized_name: str) -> List[str]:
    if not normalized_name:
        return []
    return [tok for tok in normalized_name.split() if tok]


def _has_initial_token(tokens: List[str]) -> bool:
    return any(len(tok) == 1 for tok in tokens)


def _has_compatible_initials(tokens_a: List[str], tokens_b: List[str]) -> bool:
    """Return True if same token count and each initial matches the full token's first letter."""
    if len(tokens_a) != len(tokens_b):
        return False
    for a, b in zip(tokens_a, tokens_b):
        if a == b:
            continue
        if (len(a) == 1 and b.startswith(a)) or (len(b) == 1 and a.startswith(b)):
            continue
        return False
    return True


def _sorted_pair(tokens_a: List[str], tokens_b: List[str]) -> Tuple[str, str]:
    return (" ".join(sorted(tokens_a)), " ".join(sorted(tokens_b)))


def compare_names(
    expected_name: Optional[str],
    extracted_name: Optional[str],
) -> NameComparisonResult:
    """Conservatively compare user-provided and extracted cardholder names.

    Rules:
    - Case-insensitive exact normalized match -> MATCH.
    - Complete token-set match with reordered tokens (>= 2 tokens, no initials) -> MATCH.
    - Initials / ambiguous expansion or minor OCR uncertainty -> REVIEW_REQUIRED.
    - Missing / empty / unreadable names -> REVIEW_REQUIRED.
    - Partial token overlap alone (e.g., shared surname) -> MISMATCH.
    - Clearly different names -> MISMATCH.
    - Never auto-approves using weak fuzzy similarity.
    """
    norm_expected = normalize_name(expected_name)
    norm_extracted = normalize_name(extracted_name)

    if not norm_expected:
        return NameComparisonResult(
            status=NameVerificationStatus.REVIEW_REQUIRED,
            reason="Expected cardholder name is missing or empty; manual review is required.",
            confidence=None,
        )

    if not norm_extracted:
        return NameComparisonResult(
            status=NameVerificationStatus.REVIEW_REQUIRED,
            reason="Cardholder name could not be reliably extracted from the document.",
            confidence=None,
        )

    tokens_expected = _tokenize_name(norm_expected)
    tokens_extracted = _tokenize_name(norm_extracted)

    # Exact normalized match (case-insensitive)
    if norm_expected == norm_extracted:
        return NameComparisonResult(
            status=NameVerificationStatus.MATCH,
            reason="Extracted name matches the provided cardholder name.",
            confidence=1.0,
        )

    # Complete token-set match with reordered tokens (e.g., surname-first DL layouts)
    if (
        len(tokens_expected) >= 2
        and len(tokens_expected) == len(tokens_extracted)
        and sorted(tokens_expected) == sorted(tokens_extracted)
    ):
        return NameComparisonResult(
            status=NameVerificationStatus.MATCH,
            reason="Extracted name matches the provided cardholder name with reordered tokens.",
            confidence=0.95,
        )

    # Initials or ambiguous expansion (never auto-approve)
    if _has_initial_token(tokens_expected) or _has_initial_token(tokens_extracted):
        if _has_compatible_initials(tokens_expected, tokens_extracted):
            return NameComparisonResult(
                status=NameVerificationStatus.REVIEW_REQUIRED,
                reason="Name contains initials requiring manual confirmation.",
                confidence=0.60,
            )

    # Check overall string similarity (ordered and token-sorted)
    raw_sim = SequenceMatcher(None, norm_expected, norm_extracted).ratio()
    sorted_a, sorted_b = _sorted_pair(tokens_expected, tokens_extracted)
    sorted_sim = SequenceMatcher(None, sorted_a, sorted_b).ratio()
    best_sim = max(raw_sim, sorted_sim)

    # Minor OCR uncertainty: never auto-approve, request manual review
    if best_sim >= _HIGH_UNCERTAINTY_SIMILARITY:
        return NameComparisonResult(
            status=NameVerificationStatus.REVIEW_REQUIRED,
            reason="Minor spelling or OCR difference detected; manual review is required.",
            confidence=round(best_sim, 2),
        )

    # Partial token overlap alone (e.g. parent vs child sharing surname) -> MISMATCH
    overlap = set(tokens_expected) & set(tokens_extracted)
    if overlap and len(tokens_expected) >= 2 and len(tokens_extracted) >= 2:
        # Only same-count single-token mismatch with very high similarity would hit above;
        # differing first names with shared surname must not match.
        return NameComparisonResult(
            status=NameVerificationStatus.MISMATCH,
            reason="Extracted name differs from the provided cardholder name.",
            confidence=round(1.0 - best_sim, 2),
        )

    if best_sim < _CLEAR_MISMATCH_SIMILARITY:
        return NameComparisonResult(
            status=NameVerificationStatus.MISMATCH,
            reason="Extracted name does not match the provided cardholder name.",
            confidence=round(1.0 - best_sim, 2),
        )

    return NameComparisonResult(
        status=NameVerificationStatus.REVIEW_REQUIRED,
        reason="Name comparison is inconclusive; manual review is required.",
        confidence=round(best_sim, 2),
    )
