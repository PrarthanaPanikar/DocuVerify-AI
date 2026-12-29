"""Root and health-check routes."""

from fastapi import APIRouter, Request
import httpx

from app.schemas.verification import HealthResponse, RootResponse


router = APIRouter(tags=["Health"])


async def _check_ollama_model_available(base_url: str, model: str) -> bool:
    """Perform a lightweight /api/tags check against local Ollama without inference."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            return False
        data = resp.json()
        models = data.get("models", []) if isinstance(data, dict) else []
        return any(
            isinstance(item, dict) and item.get("name") == model
            for item in models
        )
    except (httpx.HTTPError, ValueError):
        return False


@router.get("/", response_model=RootResponse, summary="API metadata")
async def root() -> RootResponse:
    """Return basic API metadata and documentation links."""
    from app.config import get_settings

    settings = get_settings()
    return RootResponse(
        service=settings.app_name,
        version=settings.app_version,
        status="running",
        docs_url="/docs",
        health_url="/health",
    )


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(request: Request) -> HealthResponse:
    """Return lightweight readiness of EasyOCR and local Ollama VLM."""
    ocr_service = getattr(request.app.state, "ocr_service", None)
    vlm_service = getattr(request.app.state, "vlm_service", None)

    ocr_available = bool(ocr_service and ocr_service.is_available())
    vlm_model = getattr(vlm_service, "model", "qwen3-vl:2b-instruct")
    base_url = getattr(vlm_service, "base_url", None)

    vlm_available = False
    if vlm_service is not None and base_url:
        vlm_available = await _check_ollama_model_available(base_url, vlm_model)

    overall_status = "healthy" if ocr_available and vlm_available else "degraded"

    return HealthResponse(
        status=overall_status,
        ocr_available=ocr_available,
        ocr_engine="easyocr",
        vlm_available=vlm_available,
        vlm_model=vlm_model,
    )
