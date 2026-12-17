"""
api/diagnostic.py — /api/diagnostic router.

Endpoints:
  POST /api/diagnostic/start                  — Generate a whole-document diagnostic assessment.
  POST /api/diagnostic/{diagnostic_id}/submit — Submit answers, evaluate, and classify topics.
  GET  /api/diagnostic/{diagnostic_id}/results — Retrieve completed diagnostic results & recommendations.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..schemas.diagnostic import (
    DiagnosticResultResponse,
    DiagnosticStartRequest,
    DiagnosticStartResponse,
    DiagnosticSubmitRequest,
)
from ..services.diagnostic_service import (
    get_diagnostic_results,
    start_diagnostic_quiz,
    submit_diagnostic_attempt,
)
from ..services.quiz_service import (
    DocumentNotFoundError,
    InvalidDocumentContentError,
)

router = APIRouter(prefix="/api/diagnostic", tags=["Diagnostic Assessment"])


# ---------------------------------------------------------------------------
# POST /api/diagnostic/start
# ---------------------------------------------------------------------------

@router.post(
    "/start",
    response_model=DiagnosticStartResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a whole-document diagnostic assessment",
    description=(
        "Generates a balanced diagnostic assessment spanning the entire uploaded document. "
        "Questions are balanced across MCQ, True/False, and Short Answer types. Topics are "
        "extracted honestly from document section headings."
    ),
    responses={
        400: {"description": "Document content error or invalid parameters"},
        404: {"description": "Document not found"},
    },
)
async def start_diagnostic(
    req: DiagnosticStartRequest,
    db: AsyncSession = Depends(get_db),
) -> DiagnosticStartResponse:
    try:
        return await start_diagnostic_quiz(req, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except InvalidDocumentContentError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnostic generation failed: {exc}",
        )


# ---------------------------------------------------------------------------
# POST /api/diagnostic/{diagnostic_id}/submit
# ---------------------------------------------------------------------------

@router.post(
    "/{diagnostic_id}/submit",
    response_model=DiagnosticResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit answers for diagnostic assessment",
    description=(
        "Evaluates submitted answers, calculates score, maps each question to a document topic, "
        "classifies each topic into Strong, Developing, Weak, or Tentative, provides evidence quotes, "
        "and prescribes the next study action."
    ),
    responses={
        404: {"description": "Diagnostic quiz not found"},
    },
)
async def submit_diagnostic(
    diagnostic_id: str,
    req: DiagnosticSubmitRequest,
    db: AsyncSession = Depends(get_db),
) -> DiagnosticResultResponse:
    try:
        return await submit_diagnostic_attempt(diagnostic_id, req.answers, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnostic evaluation failed: {exc}",
        )


# ---------------------------------------------------------------------------
# GET /api/diagnostic/{diagnostic_id}/results
# ---------------------------------------------------------------------------

@router.get(
    "/{diagnostic_id}/results",
    response_model=DiagnosticResultResponse,
    summary="Retrieve diagnostic results",
    description="Retrieves the completed evaluation, topic accuracy breakdown, and recommendations.",
    responses={
        404: {"description": "Completed diagnostic attempt not found"},
    },
)
async def get_results(
    diagnostic_id: str,
    db: AsyncSession = Depends(get_db),
) -> DiagnosticResultResponse:
    try:
        return await get_diagnostic_results(diagnostic_id, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch diagnostic results: {exc}",
        )
