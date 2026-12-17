"""
schemas/diagnostic.py — Pydantic schemas for the Diagnostic Assessment APIs.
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

from quiz_generator import GeneratedQuestion, MAX_SUPPORTED_QUESTIONS  # noqa: E402
from .document import TopicInfo


ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_PROVIDERS = {"local", "groq", "openai", "demo"}


class DiagnosticStartRequest(BaseModel):
    """Request payload for POST /api/diagnostic/start."""

    document_id: str = Field(..., description="SHA-256 fingerprint of the uploaded document")
    question_count: Optional[int] = Field(
        10,
        ge=1,
        le=MAX_SUPPORTED_QUESTIONS,
        description="Number of diagnostic questions (default 10 across entire document)",
    )
    difficulty: Optional[str] = Field("Medium", description="Target difficulty level")
    question_types: Optional[List[str]] = Field(
        default_factory=lambda: ["MCQ", "True/False", "Short Answer"],
        description="Question types to balance across the diagnostic",
    )
    provider: Optional[str] = Field("local", description="LLM provider: local, groq, openai, demo")

    @field_validator("difficulty")
    def validate_difficulty(cls, v: Optional[str]) -> str:
        if v is None:
            return "Medium"
        val = str(v).strip().lower()
        if val not in ALLOWED_DIFFICULTIES:
            raise ValueError(f"Invalid difficulty '{v}'. Must be one of: {', '.join(sorted(ALLOWED_DIFFICULTIES))}.")
        return val.capitalize()

    @field_validator("provider")
    def validate_provider(cls, v: Optional[str]) -> str:
        if v is None:
            return "local"
        val = str(v).strip().lower()
        if val not in ALLOWED_PROVIDERS:
            raise ValueError(f"Invalid provider '{v}'. Must be one of: {', '.join(sorted(ALLOWED_PROVIDERS))}.")
        return val


class DiagnosticStartResponse(BaseModel):
    """Response returned when diagnostic assessment generation completes."""

    diagnostic_id: str
    document_id: str
    title: str
    difficulty: str
    question_count: int
    provider: str
    delivery_status: str
    questions: List[GeneratedQuestion]
    topics: List[TopicInfo]
    created_at: datetime


class DiagnosticSubmitRequest(BaseModel):
    """Request payload for POST /api/diagnostic/{diagnostic_id}/submit."""

    answers: Dict[str, str] = Field(
        ...,
        description="Mapping of question_id (e.g. 'Q1') to user answer string or option letter",
    )


class TopicScoreRow(BaseModel):
    """Measured accuracy and classification status for one document topic."""

    topic_id: str
    topic: str
    pages: List[int] = []
    questions: int
    correct: int
    earned: float
    accuracy: float
    status: str  # Strong, Developing, Weak, or Strong/Developing/Weak (tentative)


class NextActionRecommendation(BaseModel):
    """Prescriptive pedagogical next step derived from diagnostic results."""

    action: str  # revise, practice, assess, advance, none
    topics: List[str] = []
    message: str


class DiagnosticResultResponse(BaseModel):
    """Complete diagnostic results, topic breakdown, and recommendations."""

    attempt_id: str
    diagnostic_id: str
    document_id: str
    total_questions: int
    correct_answers: int
    earned_points: float
    percentage: float
    topics: List[TopicScoreRow]
    strong_topics: List[str] = []
    developing_topics: List[str] = []
    weak_topics: List[str] = []
    not_assessed_topics: List[str] = []
    recommendation: NextActionRecommendation
    revision_concepts: List[Dict[str, Any]] = []
    reviews: List[Dict[str, Any]] = []
    submitted_at: datetime
