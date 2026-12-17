"""
schemas/quiz.py — Pydantic request and response schemas for Quiz generation and retrieval.

Reuses the existing GeneratedQuestion and GeneratedQuiz structures from quiz_generator.py.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# ── Import existing Pydantic models from root quiz_generator ─────────────────
_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from quiz_generator import GeneratedQuestion, MAX_SUPPORTED_QUESTIONS  # noqa: E402

ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_QUESTION_TYPES = {"mcq", "true/false", "short answer"}
ALLOWED_PROVIDERS = {"local", "groq", "openai", "demo"}


class QuizGenerateRequest(BaseModel):
    """Request payload for POST /api/quizzes/generate and /api/quizzes/generate/stream."""

    document_id: Optional[str] = Field(None, description="SHA-256 ID of the uploaded document")
    document_ids: Optional[List[str]] = Field(None, description="List of document IDs for multi-PDF assessments (up to 5+ PDFs)")
    prompt: Optional[str] = Field(
        None,
        description="Optional natural-language instruction (e.g. 'Create 5 MCQs on Self-Attention')",
    )
    user_prompt: Optional[str] = Field(
        None,
        description="Alias for prompt (accepted from frontend request payloads)",
    )
    question_count: Optional[int] = Field(
        5,
        ge=1,
        le=MAX_SUPPORTED_QUESTIONS,
        description=f"Requested number of questions (1 to {MAX_SUPPORTED_QUESTIONS})",
    )
    difficulty: Optional[str] = Field(
        "medium",
        description="Target difficulty level: 'easy', 'medium', or 'hard'",
    )
    question_types: Optional[List[str]] = Field(
        default_factory=lambda: ["MCQ"],
        description="Requested question types: 'MCQ', 'True/False', 'Short Answer'",
    )
    provider: Optional[str] = Field(
        "local",
        description="Target LLM provider: 'local', 'groq', 'openai', or 'demo'",
    )
    topic: Optional[str] = Field(
        None,
        description="Optional explicit topic focus (e.g. 'Positional Encoding')",
    )
    selected_topics: Optional[List[str]] = Field(
        default_factory=list,
        description="Optional explicit list of section/topic names to include",
    )
    excluded_topics: Optional[List[str]] = Field(
        default_factory=list,
        description="Optional explicit list of topics/sections to avoid",
    )
    type_distribution: Optional[Dict[str, int]] = Field(
        default_factory=dict,
        description="Optional itemized question count per type (e.g. {'MCQ': 3, 'True/False': 1, 'Short Answer': 1})",
    )

    @model_validator(mode="before")
    @classmethod
    def check_document_spec(cls, data: Any) -> Any:
        if isinstance(data, dict):
            doc_id = data.get("document_id")
            doc_ids = data.get("document_ids")
            if not doc_id and not doc_ids:
                raise ValueError("At least one document_id or document_ids must be specified.")
            if not doc_ids and doc_id:
                data["document_ids"] = [doc_id]
            elif doc_ids and not doc_id:
                data["document_id"] = doc_ids[0]
        return data

    @field_validator("difficulty")
    def validate_difficulty(cls, v: Optional[str]) -> str:
        if v is None:
            return "medium"
        val = str(v).strip().lower()
        if val not in ALLOWED_DIFFICULTIES:
            raise ValueError(
                f"Invalid difficulty '{v}'. Must be one of: {', '.join(sorted(ALLOWED_DIFFICULTIES))}."
            )
        return val.capitalize()

    @field_validator("provider")
    def validate_provider(cls, v: Optional[str]) -> str:
        if v is None:
            return "local"
        val = str(v).strip().lower()
        if val not in ALLOWED_PROVIDERS:
            raise ValueError(
                f"Invalid provider '{v}'. Must be one of: {', '.join(sorted(ALLOWED_PROVIDERS))}."
            )
        return val

    @field_validator("question_types")
    def validate_question_types(cls, v: Optional[List[str]]) -> List[str]:
        if not v:
            return ["MCQ"]
        normalized: List[str] = []
        for item in v:
            val = str(item).strip().lower()
            if "mcq" in val or "multiple" in val or "objective" in val or "single" in val:
                normalized.append("MCQ")
            elif "true" in val or "false" in val or "t/f" in val or "boolean" in val or "right" in val or "wrong" in val:
                normalized.append("True/False")
            elif "short" in val or "brief" in val or "descriptive" in val or "subjective" in val or "written" in val or "open" in val or val in {"sa", "s/a"}:
                normalized.append("Short Answer")
            else:
                raise ValueError(
                    f"Invalid question type '{item}'. Must be one of: MCQ, True/False, Short Answer."
                )
        return list(dict.fromkeys(normalized))  # preserve order without duplicates

    @model_validator(mode="after")
    def sync_prompt_fields(self) -> "QuizGenerateRequest":
        if self.user_prompt and not self.prompt:
            self.prompt = self.user_prompt
        elif self.prompt and not self.user_prompt:
            self.user_prompt = self.prompt
        return self


class QuizSummaryResponse(BaseModel):
    """Lightweight summary returned in quiz listings."""

    quiz_id: str
    document_id: str
    quiz_type: str
    title: str
    topic: str
    difficulty: str
    question_count: int
    provider: str
    delivery_status: str
    generation_duration_s: Optional[float] = None
    created_at: datetime

    # Continuation and honesty tracking
    remaining_count: Optional[int] = 0
    can_continue: Optional[bool] = False
    delivery_reason: Optional[str] = None


class QuizDetailResponse(BaseModel):
    """Full quiz response returned after generation or GET /api/quizzes/{id}."""

    quiz_id: str
    document_id: str
    quiz_type: str
    title: str
    topic: str
    difficulty: str
    question_count: int
    user_prompt: Optional[str] = None
    question_types: List[str] = []
    provider: str
    model: Optional[str] = None
    delivery_status: str
    generation_duration_s: Optional[float] = None
    created_at: datetime

    # Question payload adhering strictly to existing GeneratedQuestion schema
    questions: List[GeneratedQuestion]

    # Question count integrity tracking
    requested_count: Optional[int] = None
    generated_count: Optional[int] = None
    validated_count: Optional[int] = None
    rejected_count: Optional[int] = None
    duplicate_count: Optional[int] = None
    final_question_count: Optional[int] = None
    generation_status: Optional[str] = None
    remaining_count: Optional[int] = 0
    can_continue: Optional[bool] = False
    delivery_reason: Optional[str] = None

    # Provenance and grounding metadata from existing GeneratedQuiz
    source_grounding: str
    dataset_example_ids: List[str] = []
    is_demo_mode: bool = False
    generation_note: Optional[str] = None
    topic_warning: Optional[str] = None
    validation_notes: List[str] = []
    selected_sections: List[str] = []
    topic_coverage: Dict[str, Any] = {}
    missing_topics: List[str] = []

    # Canonical Assessment Configuration and Audit snapshot
    config_snapshot: Optional[Dict[str, Any]] = None
    detected_conflicts: List[Dict[str, Any]] = []
    type_allocation: Dict[str, int] = {}
    assessment_spec: Optional[Dict[str, Any]] = None
    slot_allocations: Optional[List[Dict[str, Any]]] = None
    missing_slots: Optional[List[Dict[str, Any]]] = None
    document_ids: Optional[List[str]] = None
    document_names: Optional[List[str]] = None


class PromptInterpretationRequest(BaseModel):
    """Payload for POST /api/quizzes/interpret-prompt."""

    document_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    prompt: Optional[str] = None
    question_count: Optional[int] = 5
    difficulty: Optional[str] = "Medium"
    question_types: Optional[List[str]] = Field(default_factory=lambda: ["MCQ"])
    provider: Optional[str] = "local"
    active_quiz_count: Optional[int] = None


class PromptInterpretationResponse(BaseModel):
    """Structured response from POST /api/quizzes/interpret-prompt."""

    topic: str
    focus_topics: List[str] = []
    excluded_topics: List[str] = []
    cognitive_level: str
    pedagogical_style: str
    prompt_count: Optional[int] = None
    prompt_difficulty: Optional[str] = None
    prompt_types: List[str] = []
    conflicts: List[Dict[str, Any]] = []
    pedagogical_prompt_directive: str
    effective_config: Dict[str, Any]
    question_type_distribution: Dict[str, int] = {}
    subtopics: List[str] = []
    learning_objectives: List[str] = []
    question_style: str = "conceptual"
    source_scope: Optional[str] = None
    unresolved_ambiguities: List[str] = []
    confidence: float = 1.0
    intent_type: str = "NEW_ASSESSMENT"
    is_quiz_edit: bool = False
    is_regeneration: bool = False
    edit_target_ids: List[str] = []
    edit_target_index: Optional[int] = None
    edit_target_reference: Optional[str] = None
    edit_new_type: Optional[str] = None
    edit_new_difficulty: Optional[str] = None
    edit_is_ambiguous: bool = False
    edit_clarification_prompt: Optional[str] = None


class QuizContinueRequest(BaseModel):
    """Request payload for POST /api/quizzes/{quiz_id}/continue."""

    additional_count: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_SUPPORTED_QUESTIONS,
        description="Optional additional question count to generate. Defaults to remaining unfilled quota.",
    )


class QuestionEditRequest(BaseModel):
    """Request payload for in-place question editing: POST /api/quizzes/{quiz_id}/questions/edit."""

    target_question_ids: List[str] = Field(
        ...,
        description="List of question IDs (e.g. ['Q5', 'Q10']) or 1-based indexes (e.g. ['5', '10']) to replace.",
    )
    instruction: Optional[str] = Field(
        None,
        description="Optional refinement instruction (e.g. 'Make harder', 'Scenario-based', 'Rewrite simpler', 'Improve distractors').",
    )
    provider: Optional[str] = Field(
        "local",
        description="LLM provider: 'local', 'groq', 'openai', or 'demo'",
    )
    new_difficulty: Optional[str] = Field(
        None,
        description="Optional new difficulty override ('easy', 'medium', or 'hard')",
    )
    new_question_type: Optional[str] = Field(
        None,
        description="Optional new question type override ('MCQ', 'True/False', 'Short Answer')",
    )

    @field_validator("target_question_ids")
    def validate_targets_not_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("target_question_ids cannot be empty. Specify at least one question to edit.")
        return [str(x).strip() for x in v if str(x).strip()]


class QuestionEditItem(BaseModel):
    """Audit record for a single replaced question."""

    question_id: str
    original_question: str
    replacement_question: GeneratedQuestion


class QuestionEditResponse(BaseModel):
    """Response returned by POST /api/quizzes/{quiz_id}/questions/edit."""

    quiz_id: str
    edited_question_ids: List[str]
    edited_count: int
    unchanged_count: int
    total_count: int
    replacements: List[QuestionEditItem]
    quiz: QuizDetailResponse


class SSEProgressEvent(BaseModel):
    """Structure of Server-Sent Events emitted during generation."""

    event: str
    data: Dict[str, Any]
