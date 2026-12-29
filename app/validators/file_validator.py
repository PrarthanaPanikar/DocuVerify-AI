"""Validation for uploaded document files (extension, MIME, magic bytes, size, integrity)."""

import os
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import FrozenSet

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError


ALLOWED_EXTENSIONS: FrozenSet[str] = frozenset({".pdf", ".jpg", ".jpeg", ".png"})

EXTENSION_TO_MIME: dict[str, FrozenSet[str]] = {
    ".pdf": frozenset({"application/pdf", "application/x-pdf"}),
    ".jpg": frozenset({"image/jpeg", "image/jpg", "image/pjpeg"}),
    ".jpeg": frozenset({"image/jpeg", "image/jpg", "image/pjpeg"}),
    ".png": frozenset({"image/png", "image/x-png"}),
}

GENERIC_BINARY_MIMES: FrozenSet[str] = frozenset({"application/octet-stream", ""})


class FileValidationError(Exception):
    """Raised when an uploaded file fails security or format validation."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "INVALID_FILE"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


@dataclass(frozen=True)
class ValidatedUpload:
    """Result of validating an uploaded file."""

    safe_filename: str
    extension: str
    is_pdf: bool
    content: bytes


def sanitize_filename(filename: str | None) -> str:
    """Strip directory paths and unsafe characters from a user-supplied filename."""
    if not filename:
        return "document"
    # Extract basename across both POSIX and Windows separators
    base = os.path.basename(filename.replace("\\", "/")).strip()
    if not base:
        return "document"
    # Keep only safe characters
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    cleaned = cleaned.lstrip(".")
    return cleaned[:128] if cleaned else "document"


def _matches_magic_bytes(content: bytes, extension: str) -> bool:
    """Verify file header bytes match the declared extension."""
    if extension == ".pdf":
        return b"%PDF-" in content[:1024]
    if extension in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    if extension == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    return False


def _validate_image_integrity(content: bytes) -> None:
    """Ensure image bytes can be decoded by Pillow without corruption."""
    try:
        with Image.open(BytesIO(content)) as img:
            img.verify()
        with Image.open(BytesIO(content)) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise FileValidationError(
            "Corrupted or unreadable image file.",
            status_code=400,
            error_code="CORRUPTED_IMAGE",
        ) from exc


async def validate_upload(
    file: UploadFile,
    max_file_size_bytes: int,
) -> ValidatedUpload:
    """Validate an uploaded file's filename, extension, MIME type, size, and integrity."""
    safe_name = sanitize_filename(file.filename)
    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file format '{extension or 'unknown'}'. Allowed formats: PDF, JPG, JPEG, PNG.",
            status_code=415,
            error_code="UNSUPPORTED_MEDIA_TYPE",
        )

    declared_mime = (file.content_type or "").split(";")[0].strip().lower()
    allowed_mimes = EXTENSION_TO_MIME[extension]
    if declared_mime not in allowed_mimes and declared_mime not in GENERIC_BINARY_MIMES:
        raise FileValidationError(
            f"Invalid MIME type '{declared_mime}' for '{extension}' upload.",
            status_code=415,
            error_code="INVALID_MIME_TYPE",
        )

    # Read up to max_file_size_bytes + 1 to enforce size limit without unbounded memory use
    content = await file.read(max_file_size_bytes + 1)
    if not content:
        raise FileValidationError(
            "Uploaded file is empty.",
            status_code=400,
            error_code="EMPTY_FILE",
        )

    if len(content) > max_file_size_bytes:
        max_mb = max_file_size_bytes // (1024 * 1024)
        raise FileValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
            error_code="FILE_TOO_LARGE",
        )

    if not _matches_magic_bytes(content, extension):
        raise FileValidationError(
            f"File content does not match the '{extension}' file signature.",
            status_code=400,
            error_code="INVALID_FILE_SIGNATURE",
        )

    is_pdf = extension == ".pdf"
    if not is_pdf:
        _validate_image_integrity(content)

    return ValidatedUpload(
        safe_filename=safe_name,
        extension=extension,
        is_pdf=is_pdf,
        content=content,
    )
