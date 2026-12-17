"""
models.py — SQLAlchemy ORM models for GenQuiz persistent storage.

Tables:
- documents: Uploaded PDF metadata and fingerprint.
- quizzes: Generated quiz payloads (JSON) linked to a source document.
- attempts: Submission records with evaluation output per quiz.
- learning_progress: Per-document topic mastery history.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    """SHA-256 fingerprint of the uploaded PDF bytes (hex string, 64 chars)."""

    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    preview: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_valid: Mapped[bool] = mapped_column(default=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Relative path to the saved PDF file inside data/uploads/
    pdf_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationships
    quizzes: Mapped[list["Quiz"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    progress_records: Mapped[list["LearningProgress"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


# ---------------------------------------------------------------------------
# Quizzes
# ---------------------------------------------------------------------------

class Quiz(Base):
    __tablename__ = "quizzes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    quiz_type: Mapped[str] = mapped_column(String(32), nullable=False, default="standard")
    """One of: standard | diagnostic | adaptive"""

    title: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    topic: Mapped[str] = mapped_column(String(255), nullable=False, default="General")
    difficulty: Mapped[str] = mapped_column(String(32), nullable=False, default="Medium")
    question_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    user_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    question_types: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    delivery_status: Mapped[str] = mapped_column(String(32), nullable=False, default="complete")
    generation_duration_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Full GeneratedQuiz serialized as JSON text
    quiz_payload: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationships
    document: Mapped["Document"] = relationship(back_populates="quizzes")
    attempts: Mapped[list["Attempt"]] = relationship(back_populates="quiz", cascade="all, delete-orphan")


# ---------------------------------------------------------------------------
# Attempts (quiz submissions)
# ---------------------------------------------------------------------------

class Attempt(Base):
    __tablename__ = "attempts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    quiz_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False, default="diagnostic")
    """One of: diagnostic | adaptive | standard"""

    total_questions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    earned_points: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_points: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    percentage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # Full QuizEvaluator output serialized as JSON text
    evaluation_payload: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    # User answers dict serialized as JSON
    answers_payload: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    # Full analyze_diagnostic output serialized as JSON text
    analysis_payload: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationship
    quiz: Mapped["Quiz"] = relationship(back_populates="attempts")


# ---------------------------------------------------------------------------
# Learning Progress (per document / per topic mastery tracking)
# ---------------------------------------------------------------------------

class LearningProgress(Base):
    __tablename__ = "learning_progress"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    topic_name: Mapped[str] = mapped_column(String(255), nullable=False)
    diagnostic_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latest_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    delta_pp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mastery_level: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    """One of: Weak | Developing | Strong"""
    progress_status: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    """One of: Improved | Mastered | Needs Practice | Regressed | Insufficient Data"""

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    # Relationship
    document: Mapped["Document"] = relationship(back_populates="progress_records")


# ===========================================================================
# GENQUIZ ACADEMY — Subject-Wise Quiz Library ORM Models
# ===========================================================================

class AcademySubject(Base):
    __tablename__ = "academy_subjects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    """Slug ID, e.g. 'genai', 'edge', 'cv', 'bigdata'."""

    name: Mapped[str] = mapped_column(String(128), nullable=False)
    code: Mapped[str] = mapped_column(String(32), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    icon: Mapped[str] = mapped_column(String(64), nullable=False, default="BookOpen")
    order_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Relationships
    units: Mapped[list["AcademyUnit"]] = relationship(
        back_populates="subject", cascade="all, delete-orphan", order_by="AcademyUnit.order_idx"
    )
    questions: Mapped[list["AcademyQuestion"]] = relationship(
        back_populates="subject", cascade="all, delete-orphan"
    )


class AcademyUnit(Base):
    __tablename__ = "academy_units"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    """Slug ID, e.g. 'genai_u1'."""

    subject_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("academy_subjects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    unit_number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    order_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Relationships
    subject: Mapped["AcademySubject"] = relationship(back_populates="units")
    topics: Mapped[list["AcademyTopic"]] = relationship(
        back_populates="unit", cascade="all, delete-orphan", order_by="AcademyTopic.order_idx"
    )


class AcademyTopic(Base):
    __tablename__ = "academy_topics"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    """Slug ID, e.g. 'genai_t1_1'."""

    unit_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("academy_units.id", ondelete="CASCADE"), nullable=False, index=True
    )
    topic_number: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    learning_objectives_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    key_takeaways_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    learn_content_markdown: Mapped[str] = mapped_column(Text, nullable=False, default="")
    order_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Relationships
    unit: Mapped["AcademyUnit"] = relationship(back_populates="topics")
    subtopics: Mapped[list["AcademySubtopic"]] = relationship(
        back_populates="topic", cascade="all, delete-orphan", order_by="AcademySubtopic.order_idx"
    )


class AcademySubtopic(Base):
    __tablename__ = "academy_subtopics"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    """Slug ID, e.g. 'genai_1_1_1'."""

    topic_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("academy_topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    subtopic_number: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    order_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Relationships
    topic: Mapped["AcademyTopic"] = relationship(back_populates="subtopics")
    questions: Mapped[list["AcademyQuestion"]] = relationship(
        back_populates="subtopic", cascade="all, delete-orphan"
    )


class AcademyQuestion(Base):
    __tablename__ = "academy_questions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    subtopic_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("academy_subtopics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    topic_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("academy_topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    unit_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("academy_units.id", ondelete="CASCADE"), nullable=False, index=True
    )
    subject_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("academy_subjects.id", ondelete="CASCADE"), nullable=False, index=True
    )

    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_type: Mapped[str] = mapped_column(String(32), nullable=False, default="mcq")
    """One of: mcq | true_false | short_answer"""

    options_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    """JSON dictionary string for MCQs, e.g. '{"A": "...", "B": "...", ...}'"""

    correct_answer: Mapped[str] = mapped_column(Text, nullable=False)
    """Option key 'A'/'B'/etc., 'True'/'False', or model reference answer for short_answer."""

    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    distractor_explanations_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    """JSON dictionary explaining why incorrect options are wrong."""

    difficulty: Mapped[str] = mapped_column(String(32), nullable=False, default="Medium")
    """One of: Easy | Medium | Hard"""

    bloom_level: Mapped[str] = mapped_column(String(32), nullable=False, default="Understand")
    """One of: Remember | Understand | Apply | Analyze | Evaluate"""

    source_reference: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    tags_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="[]")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationships
    subject: Mapped["AcademySubject"] = relationship(back_populates="questions")
    subtopic: Mapped["AcademySubtopic"] = relationship(back_populates="questions")
    attempts: Mapped[list["AcademyLearnerAttempt"]] = relationship(
        back_populates="question", cascade="all, delete-orphan"
    )
    bookmarks: Mapped[list["AcademyBookmark"]] = relationship(
        back_populates="question", cascade="all, delete-orphan"
    )


class AcademyLearnerAttempt(Base):
    __tablename__ = "academy_learner_attempts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    learner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    question_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("academy_questions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    subject_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    topic_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    subtopic_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    selected_answer: Mapped[str] = mapped_column(Text, nullable=False)
    is_correct: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="practice")
    """One of: learn | practice | timed | revision"""

    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    attempted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationship
    question: Mapped["AcademyQuestion"] = relationship(back_populates="attempts")


class AcademyBookmark(Base):
    __tablename__ = "academy_bookmarks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    """UUID4 string."""

    learner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    question_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("academy_questions.id", ondelete="CASCADE"), nullable=False, index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )

    # Relationship
    question: Mapped["AcademyQuestion"] = relationship(back_populates="bookmarks")

