"""Canonical document-type normalization service (stdlib-only, zero extra deps)."""

from difflib import SequenceMatcher
import re
from typing import Dict, Set, Tuple


CANONICAL_PAN_CARD = "PAN_CARD"
CANONICAL_AADHAAR_CARD = "AADHAAR_CARD"
CANONICAL_VOTER_ID = "VOTER_ID"
CANONICAL_DRIVING_LICENCE = "DRIVING_LICENCE"
CANONICAL_PASSPORT = "PASSPORT"
CANONICAL_CASTE_CERTIFICATE = "CASTE_CERTIFICATE"
CANONICAL_INCOME_CERTIFICATE = "INCOME_CERTIFICATE"
CANONICAL_DOMICILE_CERTIFICATE = "DOMICILE_CERTIFICATE"
CANONICAL_BIRTH_CERTIFICATE = "BIRTH_CERTIFICATE"
CANONICAL_UNKNOWN = "UNKNOWN"

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")

# Aliases are already normalized (lowercase, single spaces, no punctuation).
CANONICAL_ALIASES: Dict[str, Tuple[str, ...]] = {
    CANONICAL_PAN_CARD: (
        "permanent account number card",
        "permanent account number",
        "income tax department pan card",
        "income tax pan card",
        "pan card",
        "pancard",
        "pan number",
        "pan no",
        "pan id",
        "pan",
        # Common minor misspellings
        "pan crd",
        "pam card",
        "pna card",
        "paan card",
        "permanant account number card",
        "permanant account number",
        "permenant account number card",
        "permenant account number",
    ),
    CANONICAL_AADHAAR_CARD: (
        "unique identification authority of india card",
        "unique identification authority of india",
        "unique identification card",
        "aadhaar card",
        "aadhar card",
        "adhaar card",
        "adhar card",
        "aadhaarcard",
        "aadharcard",
        "adhaarcard",
        "uidai card",
        "e aadhaar",
        "eaadhaar",
        "aadhaar",
        "aadhar",
        "adhaar",
        "adhar",
        "uidai",
        "uid card",
        "aadaar",
        "aadhaer",
        "addhaar",
        "addhar",
    ),
    CANONICAL_VOTER_ID: (
        "elector photo identity card",
        "electors photo identity card",
        "election commission of india card",
        "election commission id",
        "voter identity card",
        "voter id card",
        "voter card",
        "voter id",
        "voterid",
        "epic card",
        "epic id",
        "epic no",
        "epic",
        "votar id",
        "votar card",
    ),
    CANONICAL_DRIVING_LICENCE: (
        "driving licence",
        "driving license",
        "drivers licence",
        "drivers license",
        "driver licence",
        "driver license",
        "driving lic",
        "drivng licence",
        "drivng license",
        "dl card",
        "dl no",
        "dl",
    ),
    CANONICAL_PASSPORT: (
        "indian passport",
        "republic of india passport",
        "passport",
        "pasport",
        "passprt",
    ),
    CANONICAL_CASTE_CERTIFICATE: (
        "caste certificate",
        "community certificate",
        "sc st obc certificate",
        "sc st certificate",
        "scheduled caste certificate",
        "scheduled tribe certificate",
        "other backward class certificate",
        "other backward classes certificate",
        "obc non creamy layer certificate",
        "obc ncl certificate",
        "obc certificate",
        "sc certificate",
        "st certificate",
        "ebc certificate",
        "sebc certificate",
        "general category certificate",
        "general caste certificate",
        "unreserved category certificate",
        "ur certificate",
        "cast certificate",
        "caste certificat",
        "caste cert",
        "cast certificat",
        "jati praman patra",
    ),
    CANONICAL_INCOME_CERTIFICATE: (
        "income certificate",
        "annual income certificate",
        "family income certificate",
        "incom certificate",
        "income certificat",
        "income cert",
        "aay praman patra",
    ),
    CANONICAL_DOMICILE_CERTIFICATE: (
        "domicile certificate",
        "residence certificate",
        "residential certificate",
        "permanent residence certificate",
        "nativity certificate",
        "domicil certificate",
        "domicile certificat",
        "domicile cert",
        "niwas praman patra",
    ),
    CANONICAL_BIRTH_CERTIFICATE: (
        "birth certificate",
        "certificate of birth",
        "date of birth certificate",
        "brith certificate",
        "birth certificat",
        "birth cert",
        "janam praman patra",
        "janma praman patra",
    ),
}

# Build flat lookup for fuzzy fallback, excluding very short tokens to prevent cross-type confusion.
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
_FUZZY_CANDIDATES: list[Tuple[str, str]] = []
for _canonical, _aliases in CANONICAL_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL[_alias] = _canonical
        if len(_alias) >= 5:
            _FUZZY_CANDIDATES.append((_alias, _canonical))

_SORTED_ALIASES_DESC: Tuple[Tuple[str, str], ...] = tuple(
    sorted(_ALIAS_TO_CANONICAL.items(), key=lambda pair: len(pair[0]), reverse=True)
)


def normalize_text(raw: str | None) -> str:
    """Lowercase, strip punctuation/hyphens, and collapse repeated whitespace."""
    if not raw:
        return ""
    lowered = raw.lower()
    cleaned = _PUNCT_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", cleaned).strip()


def _match_canonical_types_in_text(normalized: str) -> Set[str]:
    """Find all distinct canonical document types referenced by exact word-boundary aliases."""
    matched: Set[str] = set()
    for alias, canonical in _SORTED_ALIASES_DESC:
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            matched.add(canonical)
    return matched


def _fuzzy_match_canonical(normalized: str, threshold: float = 0.84) -> str:
    """Attempt conservative fuzzy matching for minor misspellings.

    Returns UNKNOWN if no alias meets threshold or if multiple distinct canonical
    types match closely (preventing cross-type confusion such as PAN vs Aadhaar).
    """
    if len(normalized) < 5:
        return CANONICAL_UNKNOWN

    best_score_by_type: Dict[str, float] = {}
    for alias, canonical in _FUZZY_CANDIDATES:
        score = SequenceMatcher(None, normalized, alias).ratio()
        if score >= threshold:
            prev = best_score_by_type.get(canonical, 0.0)
            if score > prev:
                best_score_by_type[canonical] = score

    if len(best_score_by_type) == 1:
        return next(iter(best_score_by_type.keys()))
    if len(best_score_by_type) > 1:
        return CANONICAL_UNKNOWN
    return CANONICAL_UNKNOWN


def normalize_document_type(raw_label: str | None) -> str:
    """Map a document description or VLM-detected label to a canonical identifier.

    Returns one of:
    - PAN_CARD
    - AADHAAR_CARD
    - VOTER_ID
    - DRIVING_LICENCE
    - PASSPORT
    - CASTE_CERTIFICATE
    - INCOME_CERTIFICATE
    - DOMICILE_CERTIFICATE
    - BIRTH_CERTIFICATE
    - UNKNOWN (when empty, unrecognized, or ambiguous)
    """
    normalized = normalize_text(raw_label)
    if not normalized:
        return CANONICAL_UNKNOWN

    exact = _ALIAS_TO_CANONICAL.get(normalized)
    if exact:
        return exact

    matched_types = _match_canonical_types_in_text(normalized)
    if len(matched_types) == 1:
        return next(iter(matched_types))
    if len(matched_types) > 1:
        # Ambiguous: references more than one distinct document type.
        return CANONICAL_UNKNOWN

    return _fuzzy_match_canonical(normalized)
