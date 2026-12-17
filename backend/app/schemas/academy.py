"""
academy.py — Pydantic schemas for GenQuiz Academy Subject-Wise Quiz Library.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SubjectSummaryResponse(BaseModel):
    id: str
    name: str
    code: str
    description: str
    icon: str
    order_idx: int
    total_units: int = 5
    total_questions: int = 0
    completed_questions: int = 0
    accuracy_percentage: float = 0.0


class SubtopicHierarchyItem(BaseModel):
    id: str
    subtopic_number: str
    title: str
    description: str
    question_count: int = 0
    difficulty_distribution: Dict[str, int] = Field(default_factory=dict)
    is_completed: bool = False


class TopicHierarchyItem(BaseModel):
    id: str
    topic_number: str
    title: str
    description: str
    learning_objectives: List[str] = Field(default_factory=list)
    key_takeaways: List[str] = Field(default_factory=list)
    subtopics: List[SubtopicHierarchyItem] = Field(default_factory=list)
    total_questions: int = 0
    completed_questions: int = 0


class UnitHierarchyItem(BaseModel):
    id: str
    unit_number: int
    title: str
    description: str
    topics: List[TopicHierarchyItem] = Field(default_factory=list)
    total_questions: int = 0


class SubjectTreeResponse(BaseModel):
    subject: SubjectSummaryResponse
    units: List[UnitHierarchyItem]


class TopicLearnResponse(BaseModel):
    topic_id: str
    topic_number: str
    title: str
    unit_title: str
    subject_name: str
    description: str
    learning_objectives: List[str] = Field(default_factory=list)
    key_takeaways: List[str] = Field(default_factory=list)
    learn_content_markdown: str
    sample_questions: List[Dict[str, Any]] = Field(default_factory=list)


class StartSessionRequest(BaseModel):
    learner_id: str = Field(..., description="Local learner UUID or identifier")
    subject_id: Optional[str] = None
    unit_id: Optional[str] = None
    topic_id: Optional[str] = None
    subtopic_id: Optional[str] = None
    question_count: int = Field(10, ge=1, le=50)
    difficulty: Optional[str] = Field("All", description="All | Easy | Medium | Hard")
    question_type: Optional[str] = Field("all", description="all | mcq | true_false | short_answer")
    mode: str = Field("practice", description="learn | practice | timed | revision")
    timed_limit_minutes: Optional[int] = Field(15, ge=1, le=180)


class AcademyQuestionItem(BaseModel):
    id: str
    subtopic_id: str
    topic_id: str
    unit_id: str
    subject_id: str
    question_text: str
    question_type: str
    options: Optional[Dict[str, str]] = None
    difficulty: str
    bloom_level: str
    source_reference: Optional[str] = None
    is_bookmarked: bool = False
    # Revealed in learn mode or after attempt
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    distractor_explanations: Optional[Dict[str, str]] = None


class QuestionSessionResponse(BaseModel):
    session_id: str
    mode: str
    total_requested: int
    available_count: int
    is_exhausted: bool = False
    exhaustion_message: Optional[str] = None
    timed_limit_seconds: Optional[int] = None
    questions: List[AcademyQuestionItem] = Field(default_factory=list)


class SubmitAttemptRequest(BaseModel):
    learner_id: str
    question_id: str
    selected_answer: str
    mode: str = "practice"
    duration_seconds: Optional[float] = None


class SubmitAttemptResponse(BaseModel):
    attempt_id: str
    question_id: str
    is_correct: bool
    correct_answer: str
    explanation: str
    distractor_explanations: Optional[Dict[str, str]] = None
    learner_stats: Dict[str, Any] = Field(default_factory=dict)


class ToggleBookmarkRequest(BaseModel):
    learner_id: str
    question_id: str


class ToggleBookmarkResponse(BaseModel):
    question_id: str
    is_bookmarked: bool


class ResetHistoryRequest(BaseModel):
    learner_id: str
    scope: str = Field("all", description="'all' or specific subject_id or topic_id")


class ResetHistoryResponse(BaseModel):
    success: bool
    cleared_attempts: int
    message: str


class LearnerAnalyticsResponse(BaseModel):
    learner_id: str
    total_attempted: int
    total_correct: int
    accuracy_percentage: float
    bookmarked_count: int
    mistake_count: int
    subject_mastery: List[Dict[str, Any]] = Field(default_factory=list)
    weak_topics: List[Dict[str, Any]] = Field(default_factory=list)
