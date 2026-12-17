"""
schemas/system.py — Pydantic schemas for the system health and telemetry endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel


class AdapterStatus(BaseModel):
    is_available: bool
    adapter_path: Optional[str] = None
    base_model: Optional[str] = None
    load_in_4bit: bool = False
    merge_lora: bool = True
    message: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    provider: str
    model: Optional[str] = None
    adapter: AdapterStatus
    cuda_available: bool
    cuda_device: Optional[str] = None
    cuda_total_vram_mb: Optional[float] = None
    cuda_free_vram_mb: Optional[float] = None
    streamlit_coexists: bool = True
    extra: Dict[str, Any] = {}
