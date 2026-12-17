"""
api/adaptive.py — /api/adaptive router.

Endpoints:
  GET  /api/adaptive/{document_id}/recommendations — Get ranked practice topics & difficulty.
  POST /api/adaptive/generate                     — Generate targeted practice quiz for weak topics.
  POST /api/adaptive/{quiz_id}/submit             — Submit practice quiz, evaluate, and update progress.
  GET  /api/adaptive/{document_id}/progress       — Get diagnostic vs latest progress comparison.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..schemas.adaptive import (
    AdaptiveGenerateRequest,
    AdaptiveProgressResponse,
    AdaptiveRecommendationsResponse,
    AdaptiveSubmitRequest,
    AdaptiveSubmitResponse,
)
from ..schemas.quiz import QuizDetailResponse
from ..services.adaptive_service import (
    generate_adaptive_quiz,
    get_adaptive_progress,
    get_adaptive_recommendations,
    submit_adaptive_attempt,
)
from ..services.quiz_service import (
    DocumentNotFoundError,
    InvalidDocumentContentError,
)

router = APIRouter(prefix="/api/adaptive", tags=["Adaptive Learning"])


# ---------------------------------------------------------------------------
# GET /api/adaptive/{document_id}/recommendations
# ---------------------------------------------------------------------------

@router.get(
    "/{document_id}/recommendations",
    response_model=AdaptiveRecommendationsResponse,
    summary="Get adaptive practice recommendations",
    description=(
        "Ranks all document topics by practice priority (Weak first, Developing second). "
        "Recommends calibrated difficulty based on recent pooled student evidence."
    ),
    responses={
        404: {"description": "Document not found"},
    },
)
async def get_recommendations(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> AdaptiveRecommendationsResponse:
    try:
        return await get_adaptive_recommendations(document_id, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to calculate recommendations: {exc}",
        )


# ---------------------------------------------------------------------------
# POST /api/adaptive/generate
# ---------------------------------------------------------------------------

@router.post(
    "/generate",
    response_model=QuizDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate targeted practice quiz for weak topics",
    description=(
        "Builds a topic-isolated sub-document holding only the selected sections, verifies text capacity, "
        "excludes repeat questions from earlier attempts, and generates a grounded adaptive practice quiz."
    ),
    responses={
        400: {"description": "Invalid topic selection or insufficient section text"},
        404: {"description": "Document not found"},
    },
)
async def generate_targeted_quiz(
    req: AdaptiveGenerateRequest,
    db: AsyncSession = Depends(get_db),
) -> QuizDetailResponse:
    try:
        return await generate_adaptive_quiz(req, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except InvalidDocumentContentError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Adaptive quiz generation failed: {exc}",
        )


# ---------------------------------------------------------------------------
# POST /api/adaptive/{quiz_id}/submit
# ---------------------------------------------------------------------------

@router.post(
    "/{quiz_id}/submit",
    response_model=AdaptiveSubmitResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit adaptive practice quiz and compare progress",
    description=(
        "Evaluates the adaptive quiz, updates topic-wise mastery in SQLite, compares the score "
        "against the diagnostic baseline, and identifies Improvement, Decline, or No Change."
    ),
    responses={
        404: {"description": "Adaptive quiz not found"},
    },
)
async def submit_adaptive(
    quiz_id: str,
    req: AdaptiveSubmitRequest,
    db: AsyncSession = Depends(get_db),
) -> AdaptiveSubmitResponse:
    try:
        return await submit_adaptive_attempt(quiz_id, req.answers, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Adaptive submission failed: {exc}",
        )


# ---------------------------------------------------------------------------
# GET /api/adaptive/{document_id}/progress
# ---------------------------------------------------------------------------

@router.get(
    "/{document_id}/progress",
    response_model=AdaptiveProgressResponse,
    summary="Get learning progress across diagnostic and adaptive attempts",
    description=(
        "Compares initial diagnostic accuracy with latest performance for every topic in the document. "
        "Calculates percentage-point changes, progress status labels, and chronological history."
    ),
    responses={
        404: {"description": "Document not found"},
    },
)
async def get_progress(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> AdaptiveProgressResponse:
    try:
        return await get_adaptive_progress(document_id, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch progress: {exc}",
        )
