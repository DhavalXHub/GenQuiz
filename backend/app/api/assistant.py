"""
api/assistant.py — /api/assistant router for conversational assistant interactions.
"""

from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..schemas.assistant import AssistantChatRequest, AssistantChatResponse
from ..services.assistant_service import get_initial_state, process_assistant_turn

router = APIRouter(prefix="/api/assistant", tags=["Conversational Assistant"])


@router.get(
    "/initial-state",
    response_model=Dict[str, Any],
    summary="Get initial conversation state",
)
async def get_initial_conversation_state_endpoint() -> Dict[str, Any]:
    return await get_initial_state()


@router.post(
    "/chat",
    response_model=AssistantChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a conversational instruction to the assistant",
    description=(
        "Processes conversational turns (e.g. creating quizzes, refining difficulty, "
        "asking document Q&A, requesting explanations). Automatically merges parameters "
        "and isolates document context."
    ),
)
async def chat_endpoint(
    req: AssistantChatRequest,
    db: AsyncSession = Depends(get_db),
) -> AssistantChatResponse:
    try:
        return await process_assistant_turn(req, db)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Conversational assistant error: {exc}",
        )
