"""PDF-to-image conversion and image loading service using PyMuPDF and Pillow."""

from pathlib import Path
from typing import List

import pymupdf
from PIL import Image


class PdfProcessingError(Exception):
    """Raised when a PDF is corrupted, encrypted, empty, or exceeds page limits."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "PDF_ERROR"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


def pdf_to_images(pdf_path: Path, max_pages: int = 5, dpi: int = 200) -> List[Image.Image]:
    """Render pages of a PDF into RGB PIL Images, enforcing page limits and integrity."""
    try:
        pdf_bytes = pdf_path.read_bytes()
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PdfProcessingError(
            "Corrupted or unreadable PDF file.",
            status_code=400,
            error_code="CORRUPTED_PDF",
        ) from exc

    try:
        if doc.needs_pass:
            raise PdfProcessingError(
                "Password-protected PDF files are not supported.",
                status_code=400,
                error_code="ENCRYPTED_PDF",
            )

        page_count = doc.page_count
        if page_count == 0:
            raise PdfProcessingError(
                "PDF file contains no pages.",
                status_code=400,
                error_code="EMPTY_PDF",
            )

        if page_count > max_pages:
            raise PdfProcessingError(
                f"PDF has {page_count} pages, exceeding the maximum allowed limit of {max_pages} pages.",
                status_code=400,
                error_code="PDF_PAGE_LIMIT_EXCEEDED",
            )

        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        images: List[Image.Image] = []

        for page_index in range(page_count):
            page = doc.load_page(page_index)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)

        return images
    except PdfProcessingError:
        raise
    except Exception as exc:
        raise PdfProcessingError(
            "Corrupted or unreadable PDF content.",
            status_code=400,
            error_code="CORRUPTED_PDF",
        ) from exc
    finally:
        doc.close()


def load_image(image_path: Path) -> Image.Image:
    """Load an image file into an RGB PIL Image."""
    with Image.open(image_path) as img:
        return img.convert("RGB")
