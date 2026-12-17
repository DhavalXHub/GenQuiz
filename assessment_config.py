"""
assessment_config.py — Canonical Assessment Configuration for GenQuiz 2.0.

Provides a single source of truth for quiz configuration throughout the entire
pipeline: React UI, API schemas, generation orchestration, model inference,
validation, persistence, and exports.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


ALLOWED_DIFFICULTIES = {"Easy", "Medium", "Hard"}
ALLOWED_QUESTION_TYPES = {"MCQ", "True/False", "Short Answer"}
ALLOWED_PROVIDERS = {"local", "groq", "openai", "demo"}


class CanonicalAssessmentConfig(BaseModel):
    """
    Canonical, normalized assessment configuration.
    Enforces deterministic precedence: structured controls are authoritative.
    """

    # Identifiers
    generation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = Field(..., description="Document SHA-256 identifier")

    # Authoritative structured settings
    requested_count: int = Field(default=5, ge=1, le=100, description="Target question count")
    selected_question_types: List[str] = Field(
        default_factory=lambda: ["MCQ"],
        description="Allowed question types: 'MCQ', 'True/False', 'Short Answer'",
    )
    difficulty: str = Field(default="Medium", description="Target difficulty: 'Easy', 'Medium', 'Hard'")
    provider: str = Field(default="local", description="Target inference provider: 'local', 'groq', 'openai', 'demo'")

    # Content & Pedagogical instructions
    user_prompt: Optional[str] = Field(None, description="Raw natural language prompt from user")
    selected_topics: List[str] = Field(default_factory=list, description="Explicit topic inclusions")
    excluded_topics: List[str] = Field(default_factory=list, description="Explicit topic exclusions")
    additional_constraints: Dict[str, Any] = Field(default_factory=dict)
    delivery_mode: str = Field(default="stream", description="'stream' or 'direct'")

    # Natural-language interpretation artifacts
    interpreted_topic: str = Field(default="General PDF Content")
    interpreted_focus: List[str] = Field(default_factory=list)
    interpreted_exclusions: List[str] = Field(default_factory=list)
    interpreted_style: str = Field(default="conceptual")
    interpreted_cognitive_level: str = Field(default="Understand")
    prompt_mentioned_count: Optional[int] = None
    prompt_mentioned_difficulty: Optional[str] = None
    prompt_mentioned_types: List[str] = Field(default_factory=list)

    # Conflict tracking
    detected_conflicts: List[Dict[str, Any]] = Field(default_factory=list)

    # Calculated allocation across selected types
    type_allocation: Dict[str, int] = Field(default_factory=dict)

    # Extended interpretation fields
    interpreted_source_scope: Optional[str] = None
    interpreted_ambiguities: List[str] = Field(default_factory=list)
    interpreted_confidence: float = 1.0

    @field_validator("difficulty", mode="before")
    def normalize_difficulty(cls, v: Any) -> str:
        if not v:
            return "Medium"
        val = str(v).strip().capitalize()
        if val not in ALLOWED_DIFFICULTIES:
            # Map common synonyms
            lower = str(v).strip().lower()
            if lower in {"easy", "beginner", "basic", "simple"}:
                return "Easy"
            elif lower in {"hard", "difficult", "advanced", "complex"}:
                return "Hard"
            return "Medium"
        return val

    @field_validator("selected_question_types", mode="before")
    def normalize_question_types(cls, v: Any) -> List[str]:
        if not v:
            return ["MCQ"]
        if isinstance(v, str):
            v = [v]
        normalized: List[str] = []
        for item in v:
            val = str(item).strip().lower()
            if "mcq" in val or "multiple" in val or "objective" in val or "single" in val:
                normalized.append("MCQ")
            elif "true" in val or "false" in val or "t/f" in val or "boolean" in val or "right" in val or "wrong" in val:
                normalized.append("True/False")
            elif "short" in val or "brief" in val or "descriptive" in val or "subjective" in val or "written" in val or "open" in val or val in {"sa", "s/a"}:
                normalized.append("Short Answer")
        out = list(dict.fromkeys(normalized))
        return out if out else ["MCQ"]

    @field_validator("provider", mode="before")
    def normalize_provider(cls, v: Any) -> str:
        if not v:
            return "local"
        val = str(v).strip().lower()
        if val in ALLOWED_PROVIDERS:
            return val
        return "local"

    @model_validator(mode="after")
    def compute_allocation_and_validate(self) -> "CanonicalAssessmentConfig":
        # Ensure selected_question_types is non-empty
        if not self.selected_question_types:
            self.selected_question_types = ["MCQ"]

        # If custom type_allocation is provided and valid, preserve or complete it
        if self.type_allocation:
            valid_alloc = {
                k: v for k, v in self.type_allocation.items()
                if k in self.selected_question_types and v > 0
            }
            alloc_sum = sum(valid_alloc.values())
            if alloc_sum == self.requested_count:
                self.type_allocation = valid_alloc
                return self
            elif 0 < alloc_sum < self.requested_count:
                remainder = self.requested_count - alloc_sum
                other_types = [t for t in self.selected_question_types if t not in valid_alloc] or self.selected_question_types
                extra_alloc = self.allocate_types(remainder, other_types)
                for t, cnt in extra_alloc.items():
                    valid_alloc[t] = valid_alloc.get(t, 0) + cnt
                self.type_allocation = valid_alloc
                return self

        # Calculate fair allocation across selected types
        self.type_allocation = self.allocate_types(
            count=self.requested_count,
            allowed_types=self.selected_question_types,
        )
        return self

    @staticmethod
    def allocate_types(count: int, allowed_types: List[str]) -> Dict[str, int]:
        """
        Distributes question count equitably across selected question types.
        Never allocates to an unselected question type.
        """
        if not allowed_types:
            return {"MCQ": count}
        n_types = len(allowed_types)
        base = count // n_types
        remainder = count % n_types

        allocation: Dict[str, int] = {}
        for idx, qtype in enumerate(allowed_types):
            allocation[qtype] = base + (1 if idx < remainder else 0)
        return allocation

    def is_type_permitted(self, qtype: str) -> bool:
        """Strict check: is a candidate question type allowed by this configuration?"""
        norm = qtype.strip()
        lower = norm.lower()
        if "mcq" in lower:
            target = "MCQ"
        elif "true" in lower or "false" in lower or "t/f" in lower:
            target = "True/False"
        elif "short" in lower:
            target = "Short Answer"
        else:
            target = norm
        return target in self.selected_question_types

    def to_snapshot(self) -> Dict[str, Any]:
        """Produces a JSON-serializable snapshot of effective configuration for database auditing."""
        return {
            "generation_id": self.generation_id,
            "document_id": self.document_id,
            "requested_count": self.requested_count,
            "selected_question_types": self.selected_question_types,
            "difficulty": self.difficulty,
            "provider": self.provider,
            "user_prompt": self.user_prompt,
            "selected_topics": self.selected_topics,
            "excluded_topics": self.excluded_topics,
            "type_allocation": self.type_allocation,
            "interpreted_topic": self.interpreted_topic,
            "interpreted_focus": self.interpreted_focus,
            "interpreted_exclusions": self.interpreted_exclusions,
            "interpreted_style": self.interpreted_style,
            "interpreted_cognitive_level": self.interpreted_cognitive_level,
            "interpreted_source_scope": self.interpreted_source_scope,
            "interpreted_ambiguities": self.interpreted_ambiguities,
            "interpreted_confidence": self.interpreted_confidence,
            "detected_conflicts": self.detected_conflicts,
        }
