"""
academy.py — FastAPI router for GenQuiz Academy Subject-Wise Quiz Library.
"""

from __future__ import annotations

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database import AsyncSessionLocal
from backend.app.schemas.academy import (
    AcademyQuestionItem,
    LearnerAnalyticsResponse,
    QuestionSessionResponse,
    ResetHistoryRequest,
    ResetHistoryResponse,
    StartSessionRequest,
    SubjectSummaryResponse,
    SubjectTreeResponse,
    SubmitAttemptRequest,
    SubmitAttemptResponse,
    ToggleBookmarkRequest,
    ToggleBookmarkResponse,
    TopicLearnResponse,
)
from backend.app.services import academy_service

router = APIRouter(prefix="/api/academy", tags=["GenQuiz Academy"])


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


# ---------------------------------------------------------------------------
# Hierarchy & Learning Materials
# ---------------------------------------------------------------------------

@router.get("/subjects", response_model=List[SubjectSummaryResponse])
async def get_subjects(
    learner_id: str = Query("anonymous_default", description="Learner UUID"),
    db: AsyncSession = Depends(get_db),
):
    """Returns the list of 4 subjects with metadata and learner progress."""
    return await academy_service.get_subjects_summary(db, learner_id)


@router.get("/subjects/{subject_id}/tree", response_model=SubjectTreeResponse)
async def get_subject_tree(
    subject_id: str,
    learner_id: str = Query("anonymous_default", description="Learner UUID"),
    db: AsyncSession = Depends(get_db),
):
    """Returns the full hierarchical syllabus tree (Units, Topics, Subtopics) for a subject."""
    res = await academy_service.get_subject_tree(db, subject_id, learner_id)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Subject '{subject_id}' not found.",
        )
    return res


@router.get("/topics/{topic_id}/learn", response_model=TopicLearnResponse)
async def get_topic_learn_material(
    topic_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Retrieves in-depth study notes, objectives, formulas, and comprehension samples for Learn Mode."""
    res = await academy_service.get_topic_learn(db, topic_id)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Topic '{topic_id}' not found.",
        )
    return res


# ---------------------------------------------------------------------------
# Sessions & Attempts (Non-Repetition Engine)
# ---------------------------------------------------------------------------

@router.post("/sessions/start", response_model=QuestionSessionResponse)
async def start_session(
    req: StartSessionRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Starts a practice, timed test, or learning session enforcing the Non-Repetition Engine.
    Filters out already attempted questions for the given learner_id.
    """
    return await academy_service.start_question_session(db, req)


@router.post("/attempts/submit", response_model=SubmitAttemptResponse)
async def submit_attempt(
    req: SubmitAttemptRequest,
    db: AsyncSession = Depends(get_db),
):
    """Verifies a learner's answer against ground truth, evaluates correctness, and records the attempt."""
    res = await academy_service.submit_attempt(db, req)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Question '{req.question_id}' not found.",
        )
    return res


# ---------------------------------------------------------------------------
# Bookmarks & Mistake Notebook
# ---------------------------------------------------------------------------

@router.post("/bookmarks/toggle", response_model=ToggleBookmarkResponse)
async def toggle_bookmark(
    req: ToggleBookmarkRequest,
    db: AsyncSession = Depends(get_db),
):
    """Toggles bookmark status of a question for learner."""
    is_bm = await academy_service.toggle_bookmark(db, req.learner_id, req.question_id)
    return ToggleBookmarkResponse(question_id=req.question_id, is_bookmarked=is_bm)


@router.get("/revision", response_model=List[AcademyQuestionItem])
async def get_revision(
    learner_id: str = Query("anonymous_default", description="Learner UUID"),
    filter_type: str = Query("all", description="'all' | 'mistakes' | 'bookmarks'"),
    db: AsyncSession = Depends(get_db),
):
    """Retrieves questions from Mistake Notebook (incorrect attempts) or Bookmarks for revision."""
    return await academy_service.get_revision_questions(db, learner_id, filter_type)


# ---------------------------------------------------------------------------
# History Reset & Analytics
# ---------------------------------------------------------------------------

@router.post("/history/reset", response_model=ResetHistoryResponse)
async def reset_history(
    req: ResetHistoryRequest,
    db: AsyncSession = Depends(get_db),
):
    """Resets learner attempt history across all subjects or a specific scope, clearing the non-repetition lock."""
    return await academy_service.reset_learner_history(db, req.learner_id, req.scope)


@router.get("/analytics", response_model=LearnerAnalyticsResponse)
async def get_analytics(
    learner_id: str = Query("anonymous_default", description="Learner UUID"),
    db: AsyncSession = Depends(get_db),
):
    """Returns learner mastery stats, accuracy, subject breakdowns, and identified weak topics."""
    return await academy_service.get_learner_analytics(db, learner_id)
