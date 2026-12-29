"""Independent, local-only document integrity and manipulation screening service.

This module looks for heuristic indicators of image editing, compositing,
inconsistent compression/sharpness, and suspicious metadata. It CANNOT prove
that a document is authentic or guarantee detection of image manipulation.
"""

from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


class IntegrityStatus(str, Enum):
    """Heuristic integrity screening outcomes (never a proof of authenticity)."""

    NO_OBVIOUS_ISSUES_DETECTED = "NO_OBVIOUS_ISSUES_DETECTED"
    SUSPICIOUS_INDICATORS = "SUSPICIOUS_INDICATORS"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    NOT_ASSESSED = "NOT_ASSESSED"


@dataclass(frozen=True)
class IntegrityAssessment:
    """Result returned by screen_document_integrity()."""

    status: IntegrityStatus
    reason: str
    indicators: Tuple[str, ...] = field(default_factory=tuple)


_EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "canva",
    "pixlr",
    "lightroom",
    "affinity",
    "coreldraw",
    "snapseed",
    "picsart",
    "paint.net",
)

_MIN_WIDTH = 120
_MIN_HEIGHT = 80


def _check_editing_metadata(image: Image.Image) -> List[str]:
    """Check image metadata for known image-editing software markers."""
    indicators: List[str] = []
    info = getattr(image, "info", {}) or {}
    meta_values: List[str] = []
    for key in ("software", "Software", "creator", "Creator", "producer", "Producer"):
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            meta_values.append(val.lower())

    try:
        exif = image.getexif()
        if exif:
            for tag_id in (305, 315):  # Software, Artist
                val = exif.get(tag_id)
                if isinstance(val, str) and val.strip():
                    meta_values.append(val.lower())
    except Exception:
        pass

    joined = " ".join(meta_values)
    for kw in _EDITING_SOFTWARE_KEYWORDS:
        if kw in joined:
            indicators.append(f"editing_software_metadata:{kw}")
            break
    return indicators


def _check_ela_anomaly(rgb_image: Image.Image) -> Optional[str]:
    """Heuristic Error Level Analysis (ELA) checking for uneven JPEG recompression."""
    buf = BytesIO()
    rgb_image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as resaved:
        diff = np.abs(
            np.asarray(rgb_image, dtype=np.int16)
            - np.asarray(resaved.convert("RGB"), dtype=np.int16)
        )

    gray_diff = diff.mean(axis=2)
    h, w = gray_diff.shape
    if h < 64 or w < 64:
        return None

    # Compare 4x4 grid cell mean differences
    cell_h, cell_w = h // 4, w // 4
    cell_means: List[float] = []
    for r in range(4):
        for c in range(4):
            patch = gray_diff[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            cell_means.append(float(patch.mean()))

    median_val = float(np.median(cell_means))
    max_val = float(np.max(cell_means))
    if max_val > 12.0 and (max_val - median_val) > 8.0:
        return "inconsistent_recompression_levels"
    return None


def _check_sharpness_variance(rgb_image: Image.Image) -> Tuple[Optional[str], bool]:
    """Compare Laplacian sharpness across regions.

    Returns (indicator_or_none, is_overall_blurry).
    """
    arr = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if h < 64 or w < 64:
        return (None, False)

    overall_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if overall_var < 15.0:
        return (None, True)

    cell_h, cell_w = h // 3, w // 3
    region_vars: List[float] = []
    for r in range(3):
        for c in range(3):
            patch = gray[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            region_vars.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))

    non_zero = [v for v in region_vars if v > 1.0]
    if len(non_zero) >= 3:
        min_v = min(non_zero)
        max_v = max(non_zero)
        if max_v > 250.0 and (max_v / max(min_v, 1.0)) > 40.0:
            return ("inconsistent_region_sharpness", False)
    return (None, False)


def screen_document_integrity(
    images: Optional[List[Image.Image]],
) -> IntegrityAssessment:
    """Run local heuristic manipulation screening on rendered document image(s).

    Guarantees:
    - Never declares a document genuine or authentic.
    - Never confuses poor overall image quality with fraud.
    - Returns NOT_ASSESSED when no images are supplied or inputs are invalid.
    """
    if not images:
        return IntegrityAssessment(
            status=IntegrityStatus.NOT_ASSESSED,
            reason="No document images were provided for integrity screening.",
        )

    indicators: List[str] = []
    any_blurry = False
    valid_count = 0

    for img in images:
        if not isinstance(img, Image.Image):
            return IntegrityAssessment(
                status=IntegrityStatus.NOT_ASSESSED,
                reason="Invalid image input; integrity screening could not be performed.",
            )

        try:
            rgb = img if img.mode == "RGB" else img.convert("RGB")
        except Exception:
            return IntegrityAssessment(
                status=IntegrityStatus.NOT_ASSESSED,
                reason="Unreadable image input; integrity screening could not be performed.",
            )

        if rgb.width < _MIN_WIDTH or rgb.height < _MIN_HEIGHT:
            return IntegrityAssessment(
                status=IntegrityStatus.REVIEW_REQUIRED,
                reason="Image resolution is too low for reliable integrity screening; manual review is required.",
                indicators=("low_resolution",),
            )

        valid_count += 1
        indicators.extend(_check_editing_metadata(img))

        try:
            ela_flag = _check_ela_anomaly(rgb)
            if ela_flag:
                indicators.append(ela_flag)
        except Exception:
            pass

        try:
            sharp_flag, is_blurry = _check_sharpness_variance(rgb)
            if is_blurry:
                any_blurry = True
            if sharp_flag:
                indicators.append(sharp_flag)
        except Exception:
            pass

    if valid_count == 0:
        return IntegrityAssessment(
            status=IntegrityStatus.NOT_ASSESSED,
            reason="No valid images available for integrity screening.",
        )

    unique_indicators = tuple(dict.fromkeys(indicators))
    if unique_indicators:
        return IntegrityAssessment(
            status=IntegrityStatus.SUSPICIOUS_INDICATORS,
            reason=(
                "Potential editing or image-consistency indicators were detected; "
                "manual review is required. This does not confirm fraud."
            ),
            indicators=unique_indicators,
        )

    if any_blurry:
        return IntegrityAssessment(
            status=IntegrityStatus.REVIEW_REQUIRED,
            reason=(
                "Document image is blurry or low-detail; manual review is required. "
                "Poor image quality is not treated as evidence of fraud."
            ),
            indicators=("overall_blur",),
        )

    return IntegrityAssessment(
        status=IntegrityStatus.NO_OBVIOUS_ISSUES_DETECTED,
        reason=(
            "No obvious manipulation indicators were detected by heuristic screening. "
            "This does not prove the document is authentic or genuine."
        ),
    )
