"""
services/adaptive_service.py — Bridge for Adaptive Learning recommendations,
targeted practice quiz generation, repeat-question exclusion, and progress comparison.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from adaptive import (  # noqa: E402
    _level,
    compute_progress,
    plan_adaptive_quiz,
    rank_practice_topics,
    recommend_difficulty,
    recommended_topics,
    run_adaptive_quiz,
    topic_evidence,
)
from diagnostic import (  # noqa: E402
    _norm,
    analyze_diagnostic,
    clean_heading,
    extract_document_topics,
)
from llm_service import LLMService  # noqa: E402
from quiz_evaluator import QuizEvaluator  # noqa: E402
from quiz_generator import GeneratedQuiz, QuizGenerator  # noqa: E402

from ..models import Attempt, Document, LearningProgress, Quiz
from ..schemas.adaptive import (
    AdaptiveGenerateRequest,
    AdaptiveProgressResponse,
    AdaptiveProgressTopicRow,
    AdaptiveRecommendationTopic,
    AdaptiveRecommendationsResponse,
    AdaptiveSubmitResponse,
    DifficultyRecommendation,
)
from ..schemas.quiz import QuizDetailResponse
from .diagnostic_service import reconstruct_document_entry
from .quiz_service import (
    DocumentNotFoundError,
    InvalidDocumentContentError,
    _load_document_data,
    _local_gpu_lock,
    _serialize_quiz_response,
    get_dataset_manager,
)


# ---------------------------------------------------------------------------
# GET /api/adaptive/{document_id}/recommendations
# ---------------------------------------------------------------------------

async def get_adaptive_recommendations(
    document_id: str,
    db: AsyncSession,
) -> AdaptiveRecommendationsResponse:
    """Calculates prioritized practice topics and recommended cognitive depth from past evidence."""
    doc, pdf_data = await _load_document_data(document_id, db)
    topics = extract_document_topics(pdf_data)
    entry = await reconstruct_document_entry(document_id, db)

    ranked_raw = rank_practice_topics(entry, topics)
    weak_recommended = recommended_topics(ranked_raw, limit=3)

    diff, rationale = recommend_difficulty(
        entry,
        weak_recommended or [r["topic"] for r in ranked_raw if r["level"] in ("Weak", "Developing")]
    )

    ranked_schemas: List[AdaptiveRecommendationTopic] = [
        AdaptiveRecommendationTopic(
            topic=r["topic"],
            topic_id=r["topic_id"],
            pages=r.get("pages", []),
            questions=r["questions"],
            accuracy=r["accuracy"],
            level=r["level"],
            status=r["status"],
            sufficient=r["sufficient"],
        )
        for r in ranked_raw
    ]

    return AdaptiveRecommendationsResponse(
        document_id=document_id,
        weakest_topics=[r["topic"] for r in ranked_raw if r["level"] == "Weak"],
        recommended_practice_topics=weak_recommended,
        recommended_difficulty=DifficultyRecommendation(
            difficulty=diff,
            rationale=rationale,
        ),
        ranked_topics=ranked_schemas,
    )


# ---------------------------------------------------------------------------
# POST /api/adaptive/generate
# ---------------------------------------------------------------------------

async def generate_adaptive_quiz(
    req: AdaptiveGenerateRequest,
    db: AsyncSession,
) -> QuizDetailResponse:
    """Generates a targeted practice quiz strictly grounded in the selected weak topic sections."""
    doc, pdf_data = await _load_document_data(req.document_id, db)
    topics = extract_document_topics(pdf_data)
    entry = await reconstruct_document_entry(req.document_id, db)

    # Match requested topic strings to actual document topic structures
    selected_norms = {_norm(clean_heading(s)) for s in req.selected_topics}
    matched_topics = [
        t for t in topics
        if _norm(clean_heading(t["name"])) in selected_norms
        or _norm(clean_heading(t.get("heading") or "")) in selected_norms
    ]

    if not matched_topics:
        raise InvalidDocumentContentError(
            f"None of the selected topics ({req.selected_topics}) were found in the uploaded document."
        )

    # Text capacity validation
    plan = plan_adaptive_quiz(matched_topics, req.question_count or 3)
    if plan["count"] == 0:
        raise InvalidDocumentContentError(
            plan.get("message") or "The selected section(s) do not contain sufficient text for grounded questions."
        )
    actual_target = plan["count"]

    # Difficulty calibration
    if req.difficulty:
        diff = req.difficulty.capitalize()
    else:
        diff, _ = recommend_difficulty(entry, [t["name"] for t in matched_topics])

    types = req.question_types or ["MCQ"]
    provider = req.provider or "local"

    dm = get_dataset_manager()
    llm = LLMService(provider=provider)
    t0 = time.perf_counter()

    def _run() -> GeneratedQuiz:
        generator = QuizGenerator(dataset_manager=dm, llm_service=llm)
        return run_adaptive_quiz(
            generator=generator,
            entry=entry,
            selected=matched_topics,
            count=actual_target,
            difficulty=diff,
            types=types,
            has_page_numbers=pdf_data.get("has_page_numbers"),
        )

    if provider == "local":
        async with _local_gpu_lock:
            quiz_obj: GeneratedQuiz = await asyncio.to_thread(_run)
    else:
        quiz_obj = await asyncio.to_thread(_run)

    dur = round(time.perf_counter() - t0, 3)
    actual_count = len(quiz_obj.questions)
    delivery_status = "complete" if actual_count >= actual_target else "partial"

    quiz_id = str(uuid.uuid4())
    topic_label = ", ".join(t["name"] for t in matched_topics)

    quiz_row = Quiz(
        id=quiz_id,
        document_id=doc.id,
        quiz_type="adaptive",
        title=f"Adaptive Practice: {topic_label}",
        topic=topic_label,
        difficulty=diff,
        question_count=actual_count,
        user_prompt=f"Adaptive practice targeting {topic_label} ({diff})",
        question_types=", ".join(types),
        provider=provider,
        model=getattr(llm, "model", None),
        delivery_status=delivery_status,
        generation_duration_s=dur,
        quiz_payload=quiz_obj.model_dump_json(),
    )
    db.add(quiz_row)
    await db.commit()
    await db.refresh(quiz_row)

    return _serialize_quiz_response(quiz_row, quiz_obj)


# ---------------------------------------------------------------------------
# POST /api/adaptive/{quiz_id}/submit
# ---------------------------------------------------------------------------

async def submit_adaptive_attempt(
    quiz_id: str,
    answers: Dict[str, str],
    db: AsyncSession,
) -> AdaptiveSubmitResponse:
    """Evaluates adaptive practice quiz, compares against diagnostic baseline, and updates progress."""
    stmt = select(Quiz).where(Quiz.id == quiz_id)
    quiz_row = (await db.execute(stmt)).scalars().first()
    if not quiz_row:
        raise DocumentNotFoundError(f"Adaptive quiz '{quiz_id}' not found.")

    doc, pdf_data = await _load_document_data(quiz_row.document_id, db)
    topics = extract_document_topics(pdf_data)

    quiz_obj = GeneratedQuiz(**json.loads(quiz_row.quiz_payload))

    # Evaluate submission
    llm = LLMService(provider=quiz_row.provider or "demo")
    evaluation = await asyncio.to_thread(QuizEvaluator.evaluate_quiz, quiz_obj, answers, llm)
    analysis = analyze_diagnostic(quiz_obj, evaluation, topics)

    attempt_id = str(uuid.uuid4())
    now_dt = datetime.now(timezone.utc)

    # Persist Attempt in SQLite
    attempt_row = Attempt(
        id=attempt_id,
        quiz_id=quiz_id,
        kind="adaptive",
        total_questions=analysis["overall"]["total_questions"],
        earned_points=analysis["overall"]["earned_points"],
        total_points=float(analysis["overall"]["total_questions"]),
        percentage=analysis["overall"]["percentage"],
        answers_payload=json.dumps(answers),
        evaluation_payload=json.dumps(evaluation),
        analysis_payload=json.dumps(analysis),
        submitted_at=now_dt,
    )
    db.add(attempt_row)
    await db.commit()
    await db.refresh(attempt_row)

    # Reconstruct updated entry directly from database (now including this attempt)
    entry = await reconstruct_document_entry(doc.id, db)
    progress_raw = compute_progress(entry, topics)

    # Upsert learning_progress rows in SQLite
    for prow in progress_raw.get("topics", []):
        t_name = prow["topic"]
        t_diag = prow["diagnostic"]
        t_latest = prow["latest"]
        t_delta = prow["change"]
        t_prog = prow["progress"]

        lp_stmt = select(LearningProgress).where(
            LearningProgress.document_id == doc.id,
            LearningProgress.topic_name == t_name,
        )
        existing_lp = (await db.execute(lp_stmt)).scalars().first()

        mastery_label = _level(t_latest) or "Not assessed"
        if existing_lp:
            existing_lp.diagnostic_accuracy = t_diag
            existing_lp.latest_accuracy = t_latest
            existing_lp.delta_pp = t_delta
            existing_lp.mastery_level = mastery_label
            existing_lp.progress_status = t_prog
            existing_lp.updated_at = now_dt
        else:
            new_lp = LearningProgress(
                id=str(uuid.uuid4()),
                document_id=doc.id,
                topic_name=t_name,
                diagnostic_accuracy=t_diag,
                latest_accuracy=t_latest,
                delta_pp=t_delta,
                mastery_level=mastery_label,
                progress_status=t_prog,
                updated_at=now_dt,
            )
            db.add(new_lp)

    await db.commit()

    progress_schema = _build_progress_response(doc.id, progress_raw)

    return AdaptiveSubmitResponse(
        attempt_id=attempt_id,
        quiz_id=quiz_id,
        document_id=doc.id,
        total_questions=analysis["overall"]["total_questions"],
        earned_points=analysis["overall"]["earned_points"],
        percentage=analysis["overall"]["percentage"],
        progress=progress_schema,
        evaluation=evaluation,
        analysis=analysis,
    )


# ---------------------------------------------------------------------------
# GET /api/adaptive/{document_id}/progress
# ---------------------------------------------------------------------------

async def get_adaptive_progress(
    document_id: str,
    db: AsyncSession,
) -> AdaptiveProgressResponse:
    """Calculates diagnostic baseline versus latest performance deltas across all document topics."""
    doc, pdf_data = await _load_document_data(document_id, db)
    topics = extract_document_topics(pdf_data)
    entry = await reconstruct_document_entry(document_id, db)
    progress_raw = compute_progress(entry, topics)
    return _build_progress_response(document_id, progress_raw)


def _build_progress_response(
    document_id: str,
    progress_raw: Dict[str, Any],
) -> AdaptiveProgressResponse:
    """Helper to convert compute_progress output to AdaptiveProgressResponse schema."""
    topic_rows = [
        AdaptiveProgressTopicRow(
            topic=r.get("topic", ""),
            pages=r.get("pages", []),
            diagnostic=r.get("diagnostic"),
            latest=r.get("latest"),
            change=r.get("change"),
            attempts=r.get("attempts", 0),
            progress=r.get("progress", "Not assessed"),
        )
        for r in progress_raw.get("topics", [])
    ]

    return AdaptiveProgressResponse(
        document_id=document_id,
        initial_diagnostic_score=progress_raw.get("initial_diagnostic_score"),
        latest_adaptive_score=progress_raw.get("latest_adaptive_score"),
        diagnostic_attempts=progress_raw.get("diagnostic_attempts", 0),
        adaptive_attempts=progress_raw.get("adaptive_attempts", 0),
        topics=topic_rows,
        improved=progress_raw.get("improved", []),
        needs_attention=progress_raw.get("needs_attention", []),
        next_topic=progress_raw.get("next_topic"),
        next_message=progress_raw.get("next_message", ""),
        history=progress_raw.get("history", []),
    )
