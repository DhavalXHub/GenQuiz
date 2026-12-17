"""
schemas/assistant.py — Request & response schemas for the Conversational AI Assistant.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from .quiz import QuizDetailResponse


class AssistantChatRequest(BaseModel):
    """Request payload for conversational interaction turn."""

    message: str = Field(..., description="User message or instruction to the conversational agent")
    document_id: Optional[str] = Field(None, description="SHA-256 fingerprint of currently selected document")
    quiz_id: Optional[str] = Field(None, description="UUID of current active quiz, if any")
    conversation_state: Optional[Dict[str, Any]] = Field(
        None,
        description="Persistent conversation state dictionary containing history and parameters",
    )
    provider: Optional[str] = Field("local", description="LLM provider: 'local', 'groq', 'openai', or 'demo'")


class AssistantChatResponse(BaseModel):
    """Response payload returned after conversational turn."""

    message: str = Field(..., description="Assistant's reply message")
    conversation_state: Dict[str, Any] = Field(..., description="Updated conversation state")
    intent: Optional[str] = Field(None, description="Classified intent for this turn")
    quiz: Optional[QuizDetailResponse] = Field(None, description="Updated or newly generated quiz, if applicable")
