"""
main.py — GenQuiz 2.0 FastAPI application entrypoint.

Start with:
    uvicorn backend.app.main:app --reload --port 8001
  (from D:\\GenQuiz root directory)

Or from inside backend/:
    uvicorn app.main:app --reload --port 8001

Swagger UI: http://localhost:8001/docs
ReDoc:      http://localhost:8001/redoc
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Ensure the existing GenQuiz root (D:\\GenQuiz) is importable ───────────────
_project_root = Path(__file__).resolve().parents[2]  # app/ -> backend/ -> D:\GenQuiz
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from .config import settings
from .database import create_tables, enable_wal_mode


# ---------------------------------------------------------------------------
# Application Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: enable WAL mode and create all database tables (idempotent).
    No model weights are pre-loaded here; the existing module-level cache in
    local_model_service._GLOBAL_MODEL_CACHE handles caching transparently
    the first time a generation endpoint is called.
    """
    await enable_wal_mode()
    await create_tables()
    yield
    # Shutdown: nothing extra needed; SQLite connections are closed by SQLAlchemy.


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=settings.api_description,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# ---------------------------------------------------------------------------
# CORS — Allow the React development server and local frontends
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global error handler — returns JSON (not HTML) for unhandled exceptions
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "detail": str(exc), "code": "INTERNAL_ERROR"},
    )


# ---------------------------------------------------------------------------
# Root endpoint
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    return {
        "app": settings.api_title,
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/api/system/health",
    }


# ---------------------------------------------------------------------------
# Register API Routers
# ---------------------------------------------------------------------------

from .api.system import router as system_router          # noqa: E402
from .api.documents import router as documents_router      # noqa: E402
from .api.quizzes import router as quizzes_router          # noqa: E402
from .api.diagnostic import router as diagnostic_router    # noqa: E402
from .api.adaptive import router as adaptive_router        # noqa: E402
from .api.assistant import router as assistant_router      # noqa: E402
from .api.academy import router as academy_router          # noqa: E402

app.include_router(system_router)
app.include_router(documents_router)
app.include_router(quizzes_router)
app.include_router(diagnostic_router)
app.include_router(adaptive_router)
app.include_router(assistant_router)
app.include_router(academy_router)
