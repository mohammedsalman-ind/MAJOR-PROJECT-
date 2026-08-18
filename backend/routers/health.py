"""Liveness and model reporting."""

from fastapi import APIRouter, HTTPException

from backend.schemas import HealthResponse, ModelInfo
from backend.services.model import registry

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    """
    `degraded` means the process is up and serving metadata and dataset routes,
    but inference will fail -- typically the backbone is not in the local HF
    cache and could not be fetched. That is a real state on the ARM laptop, and
    it is more useful than a crash loop.
    """
    ok = registry.bundle_loaded
    detail = None
    if not ok:
        detail = "model bundle not loaded; inference unavailable"
    elif registry.backbone_error:
        detail = f"backbone failed to load: {registry.backbone_error}"
    return HealthResponse(
        status="ok" if ok and not registry.backbone_error else "degraded",
        bundle_loaded=registry.bundle_loaded,
        backbone_loaded=registry.backbone_loaded,
        device=registry.device,
        detail=detail,
    )


@router.get("/model", response_model=ModelInfo)
def model_info():
    """
    Reports the UNFILTERED cross-validated error, not the bundle's own cv_mae.
    See backend/config.py: the stored figure was measured on the shot-filtered
    subset the head trained on and is optimistic.
    """
    if not registry.bundle_loaded:
        raise HTTPException(503, "model bundle not loaded")
    return ModelInfo(**registry.info())
