"""
schemas/adaptive.py — Pydantic schemas for the Adaptive Learning APIs.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from quiz_generator import MAX_SUPPORTED_QUESTIONS  # noqa: E402
from .quiz import QuizDetailResponse


class AdaptiveRecommendationTopic(BaseModel):
    """Ranked practice topic with recent pooled evidence."""

    topic: str
    topic_id: str
    pages: List[int] = []
    questions: int
    accuracy: Optional[float] = None
    level: Optional[str] = None  # Weak, Developing, Strong, or None
    status: str  # Weak, Developing, Strong, Weak (tentative), or Not assessed
    sufficient: bool


class DifficultyRecommendation(BaseModel):
    difficulty: str
    rationale: str


class AdaptiveRecommendationsResponse(BaseModel):
    """Response returned by GET /api/adaptive/{document_id}/recommendations."""

    document_id: str
    weakest_topics: List[str] = []
    recommended_practice_topics: List[str] = []
    recommended_difficulty: DifficultyRecommendation
    ranked_topics: List[AdaptiveRecommendationTopic] = []


class AdaptiveGenerateRequest(BaseModel):
    """Request payload for POST /api/adaptive/generate."""

    document_id: str = Field(..., description="Document ID to target")
    selected_topics: List[str] = Field(
        ...,
        min_length=1,
        description="List of weak topic names to target for focused practice",
    )
    question_count: Optional[int] = Field(
        3,
        ge=1,
        le=MAX_SUPPORTED_QUESTIONS,
        description="Requested questions (will be capped to section text capacity)",
    )
    difficulty: Optional[str] = Field(
        None,
        description="Optional difficulty override; defaults to recommended difficulty",
    )
    question_types: Optional[List[str]] = Field(
        default_factory=lambda: ["MCQ"],
        description="Question types requested for targeted practice",
    )
    provider: Optional[str] = Field("local", description="LLM provider: local, groq, openai, demo")


class AdaptiveSubmitRequest(BaseModel):
    """Request payload for POST /api/adaptive/{quiz_id}/submit."""

    answers: Dict[str, str] = Field(
        ...,
        description="Mapping of question_id to user answer string or option letter",
    )


class AdaptiveProgressTopicRow(BaseModel):
    """Comparative progress row for a single topic."""

    topic: str
    pages: List[int] = []
    diagnostic: Optional[float] = None
    latest: Optional[float] = None
    change: Optional[float] = None
    attempts: int
    progress: str  # Improved, Improving, Declined, No change, Not assessed, etc.


class AdaptiveProgressResponse(BaseModel):
    """Response returned by GET /api/adaptive/{document_id}/progress."""

    document_id: str
    initial_diagnostic_score: Optional[float] = None
    latest_adaptive_score: Optional[float] = None
    diagnostic_attempts: int
    adaptive_attempts: int
    topics: List[AdaptiveProgressTopicRow] = []
    improved: List[str] = []
    needs_attention: List[str] = []
    next_topic: Optional[str] = None
    next_message: str
    history: List[Dict[str, Any]] = []


class AdaptiveSubmitResponse(BaseModel):
    """Response returned by POST /api/adaptive/{quiz_id}/submit."""

    attempt_id: str
    quiz_id: str
    document_id: str
    total_questions: int
    earned_points: float
    percentage: float
    progress: AdaptiveProgressResponse
    evaluation: Dict[str, Any]
    analysis: Dict[str, Any]
