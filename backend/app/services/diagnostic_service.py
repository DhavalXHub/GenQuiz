"""
services/diagnostic_service.py — Bridge for Diagnostic Assessment generation,
scoring, topic-wise mastery classification, and SQLite persistence.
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

from diagnostic import (  # noqa: E402
    analyze_diagnostic,
    build_diagnostic_prompt,
    extract_document_topics,
    map_question_to_topic,
    recommend_next_action,
    run_diagnostic,
)
from llm_service import LLMService  # noqa: E402
from quiz_evaluator import QuizEvaluator  # noqa: E402
from quiz_generator import GeneratedQuiz, QuizGenerator  # noqa: E402

from ..config import settings
from ..models import Attempt, Document, LearningProgress, Quiz
from ..schemas.diagnostic import (
    DiagnosticResultResponse,
    DiagnosticStartRequest,
    DiagnosticStartResponse,
    NextActionRecommendation,
    TopicScoreRow,
)
from ..schemas.document import TopicInfo
from .quiz_service import (
    DocumentNotFoundError,
    InvalidDocumentContentError,
    _load_document_data,
    _local_gpu_lock,
    get_dataset_manager,
)


def _safe_topic_infos(topics: List[Dict[str, Any]]) -> List[TopicInfo]:
    """Converts diagnostic topics to TopicInfo schemas."""
    result: List[TopicInfo] = []
    for t in topics:
        result.append(TopicInfo(
            section=str(t.get("heading") or t.get("name") or ""),
            heading=str(t.get("heading") or t.get("name") or ""),
            char_count=len(t.get("text", "")),
            page_numbers=list(t.get("pages", [])),
            basis=str(t.get("basis", "heading")),
        ))
    return result


async def reconstruct_document_entry(document_id: str, db: AsyncSession) -> Dict[str, Any]:
    """
    Reconstructs the document learning history dictionary (entry) directly from SQLite.
    Guarantees that attempt history, pooled evidence, and progress survive restarts.
    """
    stmt_doc = select(Document).where(Document.id == document_id)
    doc = (await db.execute(stmt_doc)).scalars().first()
    doc_name = doc.filename if doc else "unnamed.pdf"

    stmt_attempts = (
        select(Attempt, Quiz)
        .join(Quiz, Attempt.quiz_id == Quiz.id)
        .where(Quiz.document_id == document_id)
        .order_by(Attempt.submitted_at.asc())
    )
    rows = (await db.execute(stmt_attempts)).all()

    entry: Dict[str, Any] = {
        "doc_name": doc_name,
        "attempts": [],
        "adaptive_attempts": [],
        "active": None,
        "adaptive_active": None,
        "seq": len(rows),
    }

    for attempt, quiz in rows:
        try:
            quiz_obj = GeneratedQuiz(**json.loads(quiz.quiz_payload))
        except Exception:
            continue

        analysis = json.loads(attempt.analysis_payload) if attempt.analysis_payload else {}
        evaluation = json.loads(attempt.evaluation_payload) if attempt.evaluation_payload else {}
        answers = json.loads(attempt.answers_payload) if attempt.answers_payload else {}

        att_dict = {
            "attempt_id": attempt.id,
            "kind": attempt.kind or "diagnostic",
            "created": quiz.created_at.isoformat(),
            "completed": attempt.submitted_at.isoformat(),
            "settings": {"difficulty": quiz.difficulty, "topics": [quiz.topic]},
            "quiz": quiz_obj,
            "topics": analysis.get("topics", []),
            "answers": answers,
            "evaluation": evaluation,
            "analysis": analysis,
        }

        if attempt.kind == "adaptive":
            entry["adaptive_attempts"].append(att_dict)
        else:
            entry["attempts"].append(att_dict)

    return entry


# ---------------------------------------------------------------------------
# POST /api/diagnostic/start
# ---------------------------------------------------------------------------

async def start_diagnostic_quiz(
    req: DiagnosticStartRequest,
    db: AsyncSession,
) -> DiagnosticStartResponse:
    """Generates a whole-document balanced diagnostic assessment and saves it to SQLite."""
    doc, pdf_data = await _load_document_data(req.document_id, db)

    topics = extract_document_topics(pdf_data)
    if not topics:
        raise InvalidDocumentContentError("No topics or sections could be detected in the document.")

    target_count = req.question_count or 10
    difficulty = req.difficulty or "Medium"
    types = req.question_types or ["MCQ", "True/False", "Short Answer"]
    provider = req.provider or "local"

    dm = get_dataset_manager()
    llm = LLMService(provider=provider)

    t0 = time.perf_counter()

    def _run() -> GeneratedQuiz:
        generator = QuizGenerator(dataset_manager=dm, llm_service=llm)
        return run_diagnostic(
            generator=generator,
            pdf_data=pdf_data,
            n=target_count,
            difficulty=difficulty,
            types=types,
            force_demo=(provider == "demo"),
        )

    if provider == "local":
        async with _local_gpu_lock:
            quiz_obj: GeneratedQuiz = await asyncio.to_thread(_run)
    else:
        quiz_obj = await asyncio.to_thread(_run)

    dur = round(time.perf_counter() - t0, 3)
    actual_count = len(quiz_obj.questions)
    delivery_status = "complete" if actual_count >= target_count else "partial"

    diagnostic_id = str(uuid.uuid4())
    types_csv = ", ".join(types)

    # Persist in SQLite
    quiz_row = Quiz(
        id=diagnostic_id,
        document_id=doc.id,
        quiz_type="diagnostic",
        title=f"Diagnostic Assessment: {doc.filename}",
        topic="Whole Document Diagnostic",
        difficulty=difficulty,
        question_count=actual_count,
        user_prompt=build_diagnostic_prompt(target_count, difficulty, types),
        question_types=types_csv,
        provider=provider,
        model=getattr(llm, "model", None),
        delivery_status=delivery_status,
        generation_duration_s=dur,
        quiz_payload=quiz_obj.model_dump_json(),
    )
    db.add(quiz_row)
    await db.commit()
    await db.refresh(quiz_row)

    return DiagnosticStartResponse(
        diagnostic_id=diagnostic_id,
        document_id=doc.id,
        title=quiz_row.title,
        difficulty=difficulty,
        question_count=actual_count,
        provider=provider,
        delivery_status=delivery_status,
        questions=quiz_obj.questions,
        topics=_safe_topic_infos(topics),
        created_at=quiz_row.created_at,
    )


# ---------------------------------------------------------------------------
# POST /api/diagnostic/{diagnostic_id}/submit
# ---------------------------------------------------------------------------

async def submit_diagnostic_attempt(
    diagnostic_id: str,
    answers: Dict[str, str],
    db: AsyncSession,
) -> DiagnosticResultResponse:
    """Evaluates student answers, classifies topics, updates progress, and saves attempt."""
    stmt = select(Quiz).where(Quiz.id == diagnostic_id)
    quiz_row = (await db.execute(stmt)).scalars().first()
    if not quiz_row:
        raise DocumentNotFoundError(f"Diagnostic quiz '{diagnostic_id}' not found.")

    doc, pdf_data = await _load_document_data(quiz_row.document_id, db)
    topics = extract_document_topics(pdf_data)

    quiz_obj = GeneratedQuiz(**json.loads(quiz_row.quiz_payload))

    # Evaluate answers using QuizEvaluator
    llm = LLMService(provider=quiz_row.provider or "demo")
    evaluation = await asyncio.to_thread(QuizEvaluator.evaluate_quiz, quiz_obj, answers, llm)

    # Analyze topic accuracy and derive prescriptive next action
    analysis = analyze_diagnostic(quiz_obj, evaluation, topics)

    attempt_id = str(uuid.uuid4())
    now_dt = datetime.now(timezone.utc)

    # Persist Attempt in SQLite
    attempt_row = Attempt(
        id=attempt_id,
        quiz_id=diagnostic_id,
        kind="diagnostic",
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

    # Upsert topic mastery in learning_progress table
    for row in analysis.get("topics", []):
        t_name = row["topic"]
        t_acc = row["accuracy"]
        t_status = row["status"]

        lp_stmt = select(LearningProgress).where(
            LearningProgress.document_id == doc.id,
            LearningProgress.topic_name == t_name,
        )
        existing_lp = (await db.execute(lp_stmt)).scalars().first()

        if existing_lp:
            existing_lp.diagnostic_accuracy = t_acc
            existing_lp.latest_accuracy = t_acc
            existing_lp.delta_pp = 0.0
            existing_lp.mastery_level = t_status
            existing_lp.progress_status = "Baseline Established"
            existing_lp.updated_at = now_dt
        else:
            new_lp = LearningProgress(
                id=str(uuid.uuid4()),
                document_id=doc.id,
                topic_name=t_name,
                diagnostic_accuracy=t_acc,
                latest_accuracy=t_acc,
                delta_pp=0.0,
                mastery_level=t_status,
                progress_status="Baseline Established",
                updated_at=now_dt,
            )
            db.add(new_lp)

    await db.commit()
    await db.refresh(attempt_row)

    return _build_diagnostic_result_response(attempt_row, doc.id, diagnostic_id, analysis)


# ---------------------------------------------------------------------------
# GET /api/diagnostic/{diagnostic_id}/results
# ---------------------------------------------------------------------------

async def get_diagnostic_results(
    diagnostic_id: str,
    db: AsyncSession,
) -> DiagnosticResultResponse:
    """Retrieves the latest completed evaluation and topic breakdown for a diagnostic quiz."""
    stmt = (
        select(Attempt, Quiz)
        .join(Quiz, Attempt.quiz_id == Quiz.id)
        .where(Attempt.quiz_id == diagnostic_id)
        .order_by(Attempt.submitted_at.desc())
    )
    row = (await db.execute(stmt)).first()
    if not row:
        raise DocumentNotFoundError(f"No completed attempt found for diagnostic '{diagnostic_id}'.")

    attempt, quiz = row
    analysis = json.loads(attempt.analysis_payload) if attempt.analysis_payload else {}

    return _build_diagnostic_result_response(attempt, quiz.document_id, diagnostic_id, analysis)


def _build_diagnostic_result_response(
    attempt: Attempt,
    document_id: str,
    diagnostic_id: str,
    analysis: Dict[str, Any],
) -> DiagnosticResultResponse:
    """Helper to convert analyze_diagnostic output to DiagnosticResultResponse schema."""
    topic_rows = [
        TopicScoreRow(
            topic_id=r.get("topic_id", ""),
            topic=r.get("topic", ""),
            pages=r.get("pages", []),
            questions=r.get("questions", 0),
            correct=r.get("correct", 0),
            earned=r.get("earned", 0.0),
            accuracy=r.get("accuracy", 0.0),
            status=r.get("status", "Not assessed"),
        )
        for r in analysis.get("topics", [])
    ]

    raw_rec = analysis.get("recommendation", {})
    recommendation = NextActionRecommendation(
        action=raw_rec.get("action", "none"),
        topics=raw_rec.get("topics", []),
        message=raw_rec.get("message", ""),
    )

    return DiagnosticResultResponse(
        attempt_id=attempt.id,
        diagnostic_id=diagnostic_id,
        document_id=document_id,
        total_questions=analysis.get("overall", {}).get("total_questions", 0),
        correct_answers=analysis.get("overall", {}).get("correct", 0),
        earned_points=analysis.get("overall", {}).get("earned_points", 0.0),
        percentage=analysis.get("overall", {}).get("percentage", 0.0),
        topics=topic_rows,
        strong_topics=analysis.get("strong_topics", []),
        developing_topics=analysis.get("developing_topics", []),
        weak_topics=analysis.get("weak_topics", []),
        not_assessed_topics=analysis.get("not_assessed_topics", []),
        recommendation=recommendation,
        revision_concepts=analysis.get("revision_concepts", []),
        reviews=analysis.get("reviews", []),
        submitted_at=attempt.submitted_at,
    )
