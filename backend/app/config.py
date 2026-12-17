"""
config.py — GenQuiz FastAPI application configuration.

Loads settings from environment variables (inheriting from the existing .env file
at the project root). Defaults are set to match the existing Streamlit configuration.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load the existing project-root .env, so API keys / adapter flags carry over.
_project_root = Path(__file__).resolve().parents[2]  # backend/app/ -> backend/ -> D:\GenQuiz
load_dotenv(_project_root / ".env", override=True)
os.environ.setdefault("QUIZ_VERIFIER", "off")


class Settings:
    # ── Paths ──────────────────────────────────────────────────────────────────
    project_root: Path = _project_root
    data_dir: Path = Path(os.getenv("DATA_DIR", str(_project_root / "data")))
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite+aiosqlite:///{_project_root / 'data' / 'genquiz.db'}"
    )
    uploads_dir: Path = Path(os.getenv("UPLOADS_DIR", str(_project_root / "data" / "uploads")))

    # ── API ────────────────────────────────────────────────────────────────────
    api_title: str = os.getenv("API_TITLE", "GenQuiz 2.0 API")
    api_version: str = os.getenv("API_VERSION", "2.0.0")
    api_description: str = (
        "REST API for GenQuiz 2.0 — Adaptive AI-Based Quiz Generation and Assessment. "
        "Wraps the existing fine-tuned Qwen2.5-1.5B inference, BM25+MMR retrieval, "
        "diagnostic assessment, adaptive learning, and conversational assistant engines."
    )

    # ── CORS — React development server & Production origins ───────────────────
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5174,http://127.0.0.1:5174,http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    ]

    # ── Upload limits ──────────────────────────────────────────────────────────
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024   # Default 25 MB
    allowed_content_types: tuple[str, ...] = ("application/pdf",)

    # ── Assessment Question Limits (Configurable via MAX_SUPPORTED_QUESTIONS env) ───
    max_supported_questions: int = int(os.getenv("MAX_SUPPORTED_QUESTIONS", "100"))

    # ── Inference Provider Configuration ──────────────────────────────────────
    default_provider: str = os.getenv("DEFAULT_PROVIDER", os.getenv("LLM_PROVIDER", "groq"))
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


settings = Settings()

# Ensure data directories exist on first import
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.uploads_dir.mkdir(parents=True, exist_ok=True)
