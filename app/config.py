"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings with environment variable overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "NIC Document Verification API"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Paths
    model_path: Path = Field(default=BASE_DIR / "ml" / "models" / "best.pt")
    upload_dir: Path = Field(default=BASE_DIR / "uploads")

    # Upload & PDF limits
    max_file_size_mb: int = Field(default=10, ge=1, le=100)
    max_pdf_pages: int = Field(default=5, ge=1, le=50)
    pdf_render_dpi: int = Field(default=200, ge=72, le=400)

    # YOLO classification thresholds
    yolo_high_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    yolo_low_confidence_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # OCR configuration
    tesseract_cmd: Optional[str] = None
    ocr_min_keyword_matches: int = Field(default=1, ge=1, le=10)
    ocr_lang: str = "eng"

    # EasyOCR configuration
    easyocr_languages: str = "en"
    easyocr_gpu: bool = False
    max_ocr_text_chars: int = Field(default=8000, ge=100, le=50000)

    # Gemini VLM configuration
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)

    # Local Ollama VLM configuration
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3-vl:2b-instruct"
    ollama_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    ollama_keep_alive: str = "30m"
    ollama_max_image_dim: int = Field(default=1280, ge=256, le=4096)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
