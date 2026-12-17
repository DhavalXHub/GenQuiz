"""
api/system.py — /api/system router.

Endpoints:
  GET /api/system/health — Health check with provider, adapter, and CUDA status.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..schemas.system import HealthResponse
from ..services.system_service import build_health_response

router = APIRouter(prefix="/api/system", tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="API health check",
    description=(
        "Returns the current status of the GenQuiz API, the active LLM provider, "
        "local LoRA adapter availability, and CUDA/GPU telemetry. Does NOT load "
        "model weights — it only reads adapter_config.json."
    ),
)
async def health() -> HealthResponse:
    return build_health_response()
