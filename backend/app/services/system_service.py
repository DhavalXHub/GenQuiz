"""
services/system_service.py — Telemetry and health information for GET /api/system/health.

Reuses existing local_model_service.get_adapter_status() and perf_metrics.last_report()
without loading model weights.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from local_model_service import get_adapter_status  # noqa: E402
from ..config import settings
from ..schemas.system import AdapterStatus, HealthResponse


def _cuda_info() -> Dict[str, Any]:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"available": False}
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
        return {
            "available": True,
            "device": torch.cuda.get_device_name(0),
            "total_vram_mb": round(total, 1),
            "free_vram_mb": round(total - reserved, 1),
        }
    except Exception:
        return {"available": False}


def build_health_response() -> HealthResponse:
    """
    Assembles a HealthResponse without loading any model weights.
    get_adapter_status() only reads adapter_config.json — it is fast and safe.
    """
    adapter_raw = get_adapter_status()
    adapter = AdapterStatus(
        is_available=bool(adapter_raw.get("is_available", False)),
        adapter_path=adapter_raw.get("adapter_path"),
        base_model=adapter_raw.get("base_model"),
        load_in_4bit=bool(adapter_raw.get("load_in_4bit", False)),
        merge_lora=bool(adapter_raw.get("merge_lora", True)),
        message=adapter_raw.get("message", ""),
    )

    cuda = _cuda_info()

    # Determine active model label for the response
    from llm_service import LLMService
    try:
        svc = LLMService(provider=settings.default_provider)
        info = svc.get_active_provider_info()
        provider = info.get("provider", settings.default_provider)
        model = info.get("model")
    except Exception:
        provider = settings.default_provider
        model = None

    return HealthResponse(
        status="ok",
        version=settings.api_version,
        provider=provider,
        model=model,
        adapter=adapter,
        cuda_available=cuda.get("available", False),
        cuda_device=cuda.get("device"),
        cuda_total_vram_mb=cuda.get("total_vram_mb"),
        cuda_free_vram_mb=cuda.get("free_vram_mb"),
        streamlit_coexists=True,
    )
