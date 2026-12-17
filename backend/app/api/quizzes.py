"""
api/quizzes.py — /api/quizzes router.

Endpoints:
  POST /api/quizzes/generate         — Direct synchronous quiz generation.
  POST /api/quizzes/generate/stream  — Real-time Server-Sent Events (SSE) streaming generation.
  GET  /api/quizzes/{quiz_id}        — Retrieve a generated quiz by UUID.
  GET  /api/documents/{document_id}/quizzes — List all quizzes generated for a document.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

# Ensure project root in sys.path for export_utils
_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import export_utils  # noqa: E402

from ..database import get_db
from ..schemas.quiz import (
    PromptInterpretationRequest,
    PromptInterpretationResponse,
    QuestionEditRequest,
    QuestionEditResponse,
    QuizContinueRequest,
    QuizDetailResponse,
    QuizGenerateRequest,
    QuizSummaryResponse,
)
from ..services.quiz_service import (
    DocumentNotFoundError,
    InvalidDocumentContentError,
    QuizNotFoundError,
    continue_quiz_generation,
    edit_quiz_questions,
    generate_quiz_direct,
    generate_quiz_stream,
    get_quiz_by_id,
    get_quiz_export_data,
    get_quizzes_by_document,
)

router = APIRouter(prefix="/api/quizzes", tags=["Quizzes"])


# ---------------------------------------------------------------------------
# POST /api/quizzes/interpret-prompt
# ---------------------------------------------------------------------------

@router.post(
    "/interpret-prompt",
    response_model=PromptInterpretationResponse,
    summary="Interpret natural language prompt and check configuration consistency",
    description=(
        "Analyzes a freeform natural-language prompt, extracts topic emphasis, "
        "exclusions, and cognitive level, and detects explicit contradictions against "
        "authoritative configuration controls."
    ),
)
async def interpret_prompt_endpoint(
    req: PromptInterpretationRequest,
    db: AsyncSession = Depends(get_db),
) -> PromptInterpretationResponse:
    from prompt_interpreter import interpret_user_prompt

    res = interpret_user_prompt(
        prompt_text=req.prompt,
        current_count=req.question_count or 5,
        current_difficulty=req.difficulty or "Medium",
        current_types=req.question_types or ["MCQ"],
        active_quiz_count=req.active_quiz_count,
    )

    effective_config = {
        "question_count": req.question_count or 5,
        "difficulty": (req.difficulty or "Medium").capitalize(),
        "question_types": req.question_types or ["MCQ"],
        "provider": req.provider or "local",
    }

    return PromptInterpretationResponse(
        topic=res["topic"],
        focus_topics=res["focus_topics"],
        excluded_topics=res["excluded_topics"],
        cognitive_level=res["cognitive_level"],
        pedagogical_style=res["pedagogical_style"],
        prompt_count=res["prompt_count"],
        prompt_difficulty=res["prompt_difficulty"],
        prompt_types=res["prompt_types"],
        conflicts=res["conflicts"],
        pedagogical_prompt_directive=res["pedagogical_prompt_directive"],
        effective_config=effective_config,
        question_type_distribution=res.get("question_type_distribution", {}),
        subtopics=res.get("subtopics", []),
        learning_objectives=res.get("learning_objectives", []),
        question_style=res.get("pedagogical_style", "conceptual"),
        source_scope=res.get("source_scope"),
        unresolved_ambiguities=res.get("unresolved_ambiguities", []),
        confidence=res.get("confidence", 1.0),
        is_quiz_edit=res.get("is_quiz_edit", False),
        edit_target_ids=res.get("edit_target_ids", []),
        edit_target_index=res.get("edit_target_index"),
        edit_target_reference=res.get("edit_target_reference"),
        edit_new_type=res.get("edit_new_type"),
        edit_new_difficulty=res.get("edit_new_difficulty"),
        edit_is_ambiguous=res.get("edit_is_ambiguous", False),
        edit_clarification_prompt=res.get("edit_clarification_prompt"),
    )


# ---------------------------------------------------------------------------
# POST /api/quizzes/generate
# ---------------------------------------------------------------------------

@router.post(
    "/generate",
    response_model=QuizDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate a quiz (direct)",
    description=(
        "Generates questions grounded in an uploaded PDF using the specified provider "
        "('local', 'groq', 'openai', or 'demo'). Returns complete structured quiz with "
        "MCQ options, correct answers, explanations, and exact page/section citations."
    ),
    responses={
        400: {"description": "Invalid parameters or topic mismatch in source document"},
        404: {"description": "Document not found"},
        500: {"description": "Inference or model error"},
    },
)
async def generate_quiz(
    req: QuizGenerateRequest,
    db: AsyncSession = Depends(get_db),
) -> QuizDetailResponse:
    try:
        return await generate_quiz_direct(req, db)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except InvalidDocumentContentError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        msg = str(exc)
        if "TopicMismatchError" in type(exc).__name__ or "topic mismatch" in msg.lower():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
        if "LORA_ADAPTER_NOT_FOUND" in msg or "NO_API_KEY" in msg or "DEMO_DATASET_UNAVAILABLE" in msg:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quiz generation failed: {msg}",
        )


# ---------------------------------------------------------------------------
# POST /api/quizzes/generate/stream
# ---------------------------------------------------------------------------

@router.post(
    "/generate/stream",
    summary="Generate a quiz with real-time SSE progress streaming",
    description=(
        "Streams generation progress events in real-time via Server-Sent Events (SSE). "
        "Events: generation_started, document_processing, retrieval_completed, model_loading, "
        "generating_questions, validating_questions, question_completed, generation_completed, "
        "generation_failed."
    ),
    responses={
        200: {
            "description": "SSE text/event-stream stream of progress and completed quiz payload.",
            "content": {"text/event-stream": {}},
        },
        404: {"description": "Document not found"},
    },
)
async def generate_quiz_stream_endpoint(
    req: QuizGenerateRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    return StreamingResponse(
        generate_quiz_stream(req, db),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# GET /api/quizzes/{quiz_id}
# ---------------------------------------------------------------------------

@router.get(
    "/{quiz_id}",
    response_model=QuizDetailResponse,
    summary="Retrieve quiz by ID",
)
async def get_quiz(
    quiz_id: str,
    db: AsyncSession = Depends(get_db),
) -> QuizDetailResponse:
    quiz = await get_quiz_by_id(quiz_id, db)
    if not quiz:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Quiz '{quiz_id}' not found.",
        )
    return quiz


# ---------------------------------------------------------------------------
# POST /api/quizzes/{quiz_id}/continue
# ---------------------------------------------------------------------------

@router.post(
    "/{quiz_id}/continue",
    response_model=QuizDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Continue/resume quiz generation",
    description=(
        "Resumes generation for a partially delivered quiz or adds additional questions up to target. "
        "Preserves all existing questions, excludes them to prevent duplicates, and atomically updates the quiz."
    ),
    responses={
        400: {"description": "Invalid parameters or topic mismatch"},
        404: {"description": "Quiz or document not found"},
        500: {"description": "Generation or model inference error"},
    },
)
async def continue_quiz(
    quiz_id: str,
    req: Optional[QuizContinueRequest] = None,
    db: AsyncSession = Depends(get_db),
) -> QuizDetailResponse:
    if req is None:
        req = QuizContinueRequest()
    try:
        return await continue_quiz_generation(quiz_id, req, db)
    except QuizNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except InvalidDocumentContentError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        msg = str(exc)
        if "TopicMismatchError" in type(exc).__name__ or "topic mismatch" in msg.lower():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Continuing quiz generation failed: {msg}",
        )


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# POST /api/quizzes/{quiz_id}/questions/edit
# ---------------------------------------------------------------------------

@router.post(
    "/{quiz_id}/questions/edit",
    response_model=QuestionEditResponse,
    status_code=status.HTTP_200_OK,
    summary="Edit and replace specific quiz questions in-place",
    description=(
        "Intelligently replaces specified questions (e.g. Q5 and Q10) in an existing quiz. "
        "Retrieves only the necessary source passage contexts, generates replacements "
        "using parallel micro-batching without regenerating unchanged questions, "
        "validates grounding against the source PDF, and transactionally updates the quiz."
    ),
    responses={
        400: {"description": "Invalid parameters, unknown question ID, or validation failure"},
        404: {"description": "Quiz or document not found"},
        500: {"description": "Generation or inference error"},
    },
)
async def edit_quiz_questions_endpoint(
    quiz_id: str,
    req: QuestionEditRequest,
    db: AsyncSession = Depends(get_db),
) -> QuestionEditResponse:
    try:
        return await edit_quiz_questions(quiz_id, req, db)
    except QuizNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except (InvalidDocumentContentError, ValueError) as exc:
        logger.error(f"In-place question editing 400 error: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        msg = str(exc)
        if "not found in quiz" in msg.lower() or "insufficient source" in msg.lower():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"In-place question editing failed: {msg}",
        )


# GET /api/documents/{document_id}/quizzes
# ---------------------------------------------------------------------------

@router.get(
    "/by-document/{document_id}",
    response_model=List[QuizSummaryResponse],
    summary="List all quizzes generated for a document",
)
async def list_quizzes_for_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[QuizSummaryResponse]:
    return await get_quizzes_by_document(document_id, db)


# ---------------------------------------------------------------------------
# GET /api/quizzes/{quiz_id}/export/pdf
# ---------------------------------------------------------------------------

@router.get(
    "/{quiz_id}/export/pdf",
    summary="Export quiz as formatted PDF document",
    description="Generates and streams a formatted PDF report with ReportLab. Modes: 'with_answers', 'questions_only', 'answer_key'.",
    responses={
        200: {"content": {"application/pdf": {}}, "description": "Binary PDF file stream"},
        400: {"description": "Invalid export mode"},
        404: {"description": "Quiz not found"},
    },
)
async def export_quiz_pdf(
    quiz_id: str,
    mode: str = Query("with_answers", description="Export mode: 'with_answers', 'questions_only', or 'answer_key'"),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    normalized_mode = mode.lower().strip()
    if normalized_mode not in {"with_answers", "questions_only", "answer_key"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid export mode '{mode}'. Must be 'with_answers', 'questions_only', or 'answer_key'.",
        )

    export_data = await get_quiz_export_data(quiz_id, db)
    if not export_data:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Quiz '{quiz_id}' not found.")

    quiz_obj, doc_filename, latest_eval = export_data

    try:
        pdf_bytes = export_utils.generate_assessment_pdf(
            quiz=quiz_obj,
            mode=normalized_mode,
            document_filename=doc_filename,
            evaluation=latest_eval if normalized_mode == "with_answers" else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate PDF: {exc}",
        )

    safe_title = re.sub(r"[^\w\-_\. ]", "_", quiz_obj.title or "quiz").strip() or "quiz"
    filename = f"{safe_title}_{normalized_mode}.pdf"

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-cache",
        },
    )


# ---------------------------------------------------------------------------
# GET /api/quizzes/{quiz_id}/export/docx
# ---------------------------------------------------------------------------

@router.get(
    "/{quiz_id}/export/docx",
    summary="Export quiz as editable Word (.docx) document",
    description="Generates and streams an editable Word (.docx) file with python-docx. Modes: 'with_answers', 'questions_only', 'answer_key'.",
    responses={
        200: {
            "content": {
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {}
            },
            "description": "Binary Word DOCX stream",
        },
        400: {"description": "Invalid export mode"},
        404: {"description": "Quiz not found"},
    },
)
async def export_quiz_docx(
    quiz_id: str,
    mode: str = Query("with_answers", description="Export mode: 'with_answers', 'questions_only', or 'answer_key'"),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    normalized_mode = mode.lower().strip()
    if normalized_mode not in {"with_answers", "questions_only", "answer_key"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid export mode '{mode}'. Must be 'with_answers', 'questions_only', or 'answer_key'.",
        )

    export_data = await get_quiz_export_data(quiz_id, db)
    if not export_data:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Quiz '{quiz_id}' not found.")

    quiz_obj, doc_filename, latest_eval = export_data

    try:
        docx_bytes = export_utils.generate_assessment_docx(
            quiz=quiz_obj,
            mode=normalized_mode,
            document_filename=doc_filename,
            evaluation=latest_eval if normalized_mode == "with_answers" else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate Word DOCX: {exc}",
        )

    safe_title = re.sub(r"[^\w\-_\. ]", "_", quiz_obj.title or "quiz").strip() or "quiz"
    filename = f"{safe_title}_{normalized_mode}.docx"

    return StreamingResponse(
        io.BytesIO(docx_bytes),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-cache",
        },
    )
