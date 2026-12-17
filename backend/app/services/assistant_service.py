"""
services/assistant_service.py — Bridge between FastAPI and conversational_agent.py.
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# ── Ensure project root is importable ────────────────────────────────────────
_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from conversational_agent import (  # noqa: E402
    ensure_conversation_state,
    get_initial_conversation_state,
    handle_conversational_turn,
)
from llm_service import LLMService  # noqa: E402
from quiz_generator import GeneratedQuiz, QuizGenerator  # noqa: E402

from ..models import Quiz
from ..schemas.assistant import AssistantChatRequest, AssistantChatResponse
from ..schemas.quiz import QuizDetailResponse
from .quiz_service import (
    _load_document_data,
    _local_gpu_lock,
    _serialize_quiz_response,
    get_dataset_manager,
)


async def get_initial_state() -> Dict[str, Any]:
    """Returns a clean initial conversation state."""
    return get_initial_conversation_state()


async def process_assistant_turn(
    req: AssistantChatRequest,
    db: AsyncSession,
) -> AssistantChatResponse:
    """
    Executes a conversational turn using the existing conversational_agent engine.
    Safely acquires _local_gpu_lock if provider == 'local'.
    """
    conv_state = ensure_conversation_state(req.conversation_state)

    # 1. Load document data if provided
    pdf_data: Optional[Dict[str, Any]] = None
    doc_row = None
    if req.document_id:
        try:
            doc_row, pdf_data = await _load_document_data(req.document_id, db)
        except Exception:
            pdf_data = None

    # 2. Load active quiz if provided
    current_quiz: Optional[GeneratedQuiz] = None
    if req.quiz_id:
        stmt = select(Quiz).where(Quiz.id == req.quiz_id)
        existing_quiz_row = (await db.execute(stmt)).scalars().first()
        if existing_quiz_row and existing_quiz_row.quiz_payload:
            try:
                current_quiz = GeneratedQuiz.model_validate_json(existing_quiz_row.quiz_payload)
            except Exception:
                current_quiz = None

    # 3. Initialize generator and services
    dm = get_dataset_manager()
    llm = LLMService(provider=req.provider or "local")

    def _execute_turn() -> Tuple[str, Optional[GeneratedQuiz]]:
        gen = QuizGenerator(dataset_manager=dm, llm_service=llm)
        return handle_conversational_turn(
            user_message=req.message,
            conv_state=conv_state,
            generator=gen,
            pdf_data=pdf_data,
            current_quiz=current_quiz,
            force_demo=(req.provider == "demo"),
        )

    # 4. Protect local GPU inference
    if req.provider == "local":
        async with _local_gpu_lock:
            assistant_reply, resulting_quiz = await asyncio.to_thread(_execute_turn)
    else:
        assistant_reply, resulting_quiz = await asyncio.to_thread(_execute_turn)

    # 5. Persist resulting quiz if newly created or modified
    quiz_resp: Optional[QuizDetailResponse] = None
    if resulting_quiz and resulting_quiz != current_quiz and doc_row:
        if req.quiz_id and existing_quiz_row:
            # Update existing quiz row transactionally in-place
            existing_quiz_row.quiz_payload = resulting_quiz.model_dump_json()
            existing_quiz_row.question_count = len(resulting_quiz.questions)
            await db.commit()
            await db.refresh(existing_quiz_row)
            quiz_resp = _serialize_quiz_response(existing_quiz_row, resulting_quiz)
        else:
            new_quiz_id = str(uuid.uuid4())
            quiz_row = Quiz(
                id=new_quiz_id,
                document_id=doc_row.id,
                quiz_type="standard",
                title=resulting_quiz.title or "Conversational Quiz",
                topic=resulting_quiz.topic or "General",
                difficulty=resulting_quiz.difficulty or "Medium",
                question_count=len(resulting_quiz.questions),
                user_prompt=req.message,
                question_types=", ".join(list(dict.fromkeys(q.question_type for q in resulting_quiz.questions))),
                provider=req.provider or "local",
                model=getattr(llm, "model", None),
                delivery_status="complete",
                quiz_payload=resulting_quiz.model_dump_json(),
            )
            db.add(quiz_row)
            await db.commit()
            await db.refresh(quiz_row)
            quiz_resp = _serialize_quiz_response(quiz_row, resulting_quiz)

    return AssistantChatResponse(
        message=assistant_reply,
        conversation_state=conv_state,
        intent=conv_state.get("last_intent"),
        quiz=quiz_resp,
    )
