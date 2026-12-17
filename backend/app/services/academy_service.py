"""
academy_service.py — Service layer for GenQuiz Academy Subject-Wise Quiz Library.

Handles:
- Subject & curriculum hierarchy retrieval with progress telemetry
- Learn mode study material retrieval
- Non-repetition question session generator with bank exhaustion handling
- Answer verification across MCQ, True/False, and Short Answer
- Bookmarking and Mistake Notebook tracking
- Learner history reset for full question bank replay
- Learner mastery analytics
"""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import case, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.models import (
    AcademyBookmark,
    AcademyLearnerAttempt,
    AcademyQuestion,
    AcademySubject,
    AcademySubtopic,
    AcademyTopic,
    AcademyUnit,
)
from backend.app.schemas.academy import (
    AcademyQuestionItem,
    LearnerAnalyticsResponse,
    QuestionSessionResponse,
    ResetHistoryResponse,
    StartSessionRequest,
    SubjectSummaryResponse,
    SubjectTreeResponse,
    SubmitAttemptRequest,
    SubmitAttemptResponse,
    SubtopicHierarchyItem,
    TopicHierarchyItem,
    TopicLearnResponse,
    UnitHierarchyItem,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Curriculum Navigation & Hierarchy
# ---------------------------------------------------------------------------

async def get_subjects_summary(db: AsyncSession, learner_id: str) -> List[SubjectSummaryResponse]:
    """Returns all 4 subjects with total questions and learner progress."""
    subjects_res = await db.execute(select(AcademySubject).order_by(AcademySubject.order_idx))
    subjects = subjects_res.scalars().all()

    summaries = []
    for s in subjects:
        # Total questions in this subject
        q_count_res = await db.execute(
            select(func.count(AcademyQuestion.id)).where(AcademyQuestion.subject_id == s.id)
        )
        total_questions = q_count_res.scalar() or 0

        # Learner attempts in this subject
        attempts_res = await db.execute(
            select(
                func.count(func.distinct(AcademyLearnerAttempt.question_id)),
                func.sum(case((AcademyLearnerAttempt.is_correct == True, 1), else_=0)),
                func.count(AcademyLearnerAttempt.id),
            ).where(
                AcademyLearnerAttempt.learner_id == learner_id,
                AcademyLearnerAttempt.subject_id == s.id,
            )
        )
        distinct_completed, total_correct, total_attempts = attempts_res.first() or (0, 0, 0)
        distinct_completed = distinct_completed or 0
        total_correct = total_correct or 0
        total_attempts = total_attempts or 0

        accuracy = round((total_correct / total_attempts) * 100, 1) if total_attempts > 0 else 0.0

        summaries.append(
            SubjectSummaryResponse(
                id=s.id,
                name=s.name,
                code=s.code,
                description=s.description,
                icon=s.icon,
                order_idx=s.order_idx,
                total_units=5,
                total_questions=total_questions,
                completed_questions=distinct_completed,
                accuracy_percentage=accuracy,
            )
        )
    return summaries


async def get_subject_tree(db: AsyncSession, subject_id: str, learner_id: str) -> Optional[SubjectTreeResponse]:
    """Returns the full hierarchical syllabus tree for a subject with nested progress."""
    subj_res = await db.execute(select(AcademySubject).where(AcademySubject.id == subject_id))
    subject = subj_res.scalar_one_or_none()
    if not subject:
        return None

    # Load attempted question IDs for learner
    learner_attempts_res = await db.execute(
        select(AcademyLearnerAttempt.question_id).where(
            AcademyLearnerAttempt.learner_id == learner_id,
            AcademyLearnerAttempt.subject_id == subject_id,
        )
    )
    attempted_qids: Set[str] = set(learner_attempts_res.scalars().all())

    # Load units, topics, subtopics
    units_res = await db.execute(
        select(AcademyUnit)
        .where(AcademyUnit.subject_id == subject_id)
        .order_by(AcademyUnit.order_idx)
    )
    units = units_res.scalars().all()

    unit_items = []
    total_subject_questions = 0

    for u in units:
        topics_res = await db.execute(
            select(AcademyTopic)
            .where(AcademyTopic.unit_id == u.id)
            .order_by(AcademyTopic.order_idx)
        )
        topics = topics_res.scalars().all()

        topic_items = []
        unit_question_count = 0

        for t in topics:
            subtopics_res = await db.execute(
                select(AcademySubtopic)
                .where(AcademySubtopic.topic_id == t.id)
                .order_by(AcademySubtopic.order_idx)
            )
            subtopics = subtopics_res.scalars().all()

            subtopic_items = []
            topic_question_count = 0
            topic_completed_count = 0

            for st in subtopics:
                # Questions in this subtopic
                qs_res = await db.execute(
                    select(AcademyQuestion.id, AcademyQuestion.difficulty).where(
                        AcademyQuestion.subtopic_id == st.id
                    )
                )
                qs_data = qs_res.all()
                st_q_count = len(qs_data)
                topic_question_count += st_q_count

                diff_dist = {"Easy": 0, "Medium": 0, "Hard": 0}
                st_completed = True if st_q_count > 0 else False

                for q_id, diff in qs_data:
                    diff_dist[diff] = diff_dist.get(diff, 0) + 1
                    if q_id in attempted_qids:
                        topic_completed_count += 1
                    else:
                        st_completed = False

                subtopic_items.append(
                    SubtopicHierarchyItem(
                        id=st.id,
                        subtopic_number=st.subtopic_number,
                        title=st.title,
                        description=st.description,
                        question_count=st_q_count,
                        difficulty_distribution=diff_dist,
                        is_completed=st_completed,
                    )
                )

            unit_question_count += topic_question_count

            learning_objectives = []
            key_takeaways = []
            try:
                learning_objectives = json.loads(t.learning_objectives_json)
            except Exception:
                pass
            try:
                key_takeaways = json.loads(t.key_takeaways_json)
            except Exception:
                pass

            topic_items.append(
                TopicHierarchyItem(
                    id=t.id,
                    topic_number=t.topic_number,
                    title=t.title,
                    description=t.description,
                    learning_objectives=learning_objectives,
                    key_takeaways=key_takeaways,
                    subtopics=subtopic_items,
                    total_questions=topic_question_count,
                    completed_questions=topic_completed_count,
                )
            )

        total_subject_questions += unit_question_count
        unit_items.append(
            UnitHierarchyItem(
                id=u.id,
                unit_number=u.unit_number,
                title=u.title,
                description=u.description,
                topics=topic_items,
                total_questions=unit_question_count,
            )
        )

    # Subject summary
    subject_summary = SubjectSummaryResponse(
        id=subject.id,
        name=subject.name,
        code=subject.code,
        description=subject.description,
        icon=subject.icon,
        order_idx=subject.order_idx,
        total_units=len(units),
        total_questions=total_subject_questions,
        completed_questions=len(attempted_qids),
        accuracy_percentage=0.0,
    )

    return SubjectTreeResponse(subject=subject_summary, units=unit_items)


async def get_topic_learn(db: AsyncSession, topic_id: str) -> Optional[TopicLearnResponse]:
    """Retrieves rich learning study notes and comprehension checkpoints for a topic."""
    res = await db.execute(
        select(AcademyTopic)
        .options(selectinload(AcademyTopic.unit).selectinload(AcademyUnit.subject))
        .where(AcademyTopic.id == topic_id)
    )
    topic = res.scalar_one_or_none()
    if not topic:
        return None

    objectives = []
    takeaways = []
    try:
        objectives = json.loads(topic.learning_objectives_json)
    except Exception:
        pass
    try:
        takeaways = json.loads(topic.key_takeaways_json)
    except Exception:
        pass

    # Sample comprehension questions for this topic
    sample_q_res = await db.execute(
        select(AcademyQuestion).where(AcademyQuestion.topic_id == topic_id).limit(2)
    )
    samples = []
    for q in sample_q_res.scalars().all():
        opts = {}
        try:
            opts = json.loads(q.options_json) if q.options_json else {}
        except Exception:
            pass
        samples.append(
            {
                "id": q.id,
                "question": q.question_text,
                "type": q.question_type,
                "options": opts,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
            }
        )

    return TopicLearnResponse(
        topic_id=topic.id,
        topic_number=topic.topic_number,
        title=topic.title,
        unit_title=topic.unit.title if topic.unit else "",
        subject_name=topic.unit.subject.name if (topic.unit and topic.unit.subject) else "",
        description=topic.description,
        learning_objectives=objectives,
        key_takeaways=takeaways,
        learn_content_markdown=topic.learn_content_markdown,
        sample_questions=samples,
    )


# ---------------------------------------------------------------------------
# Non-Repetition Session Generation
# ---------------------------------------------------------------------------

async def start_question_session(
    db: AsyncSession, req: StartSessionRequest
) -> QuestionSessionResponse:
    """
    Creates a new practice or test session enforcing the NON-REPETITION engine.
    Filters out already attempted questions for learner_id unless bank is exhausted.
    """
    session_id = str(uuid.uuid4())

    # Build base question query
    stmt = select(AcademyQuestion)

    if req.subtopic_id:
        stmt = stmt.where(AcademyQuestion.subtopic_id == req.subtopic_id)
    elif req.topic_id:
        stmt = stmt.where(AcademyQuestion.topic_id == req.topic_id)
    elif req.unit_id:
        stmt = stmt.where(AcademyQuestion.unit_id == req.unit_id)
    elif req.subject_id:
        stmt = stmt.where(AcademyQuestion.subject_id == req.subject_id)

    if req.difficulty and req.difficulty.lower() != "all":
        stmt = stmt.where(AcademyQuestion.difficulty == req.difficulty.capitalize())

    if req.question_type and req.question_type.lower() != "all":
        stmt = stmt.where(AcademyQuestion.question_type == req.question_type.lower())

    # Get total bank count matching these filters
    total_bank_res = await db.execute(stmt)
    all_matching_questions = total_bank_res.scalars().all()
    total_bank_count = len(all_matching_questions)

    if total_bank_count == 0:
        return QuestionSessionResponse(
            session_id=session_id,
            mode=req.mode,
            total_requested=req.question_count,
            available_count=0,
            is_exhausted=True,
            exhaustion_message="No questions match the selected filters. Try broadening the difficulty or question type.",
            questions=[],
        )

    # 1. Fetch learner attempts to enforce non-repetition
    attempted_res = await db.execute(
        select(AcademyLearnerAttempt.question_id).where(
            AcademyLearnerAttempt.learner_id == req.learner_id
        )
    )
    attempted_ids: Set[str] = set(attempted_res.scalars().all())

    # 2. Separate unattempted vs already attempted
    unattempted_pool = [q for q in all_matching_questions if q.id not in attempted_ids]

    is_exhausted = False
    exhaustion_message = None

    if len(unattempted_pool) == 0:
        # All questions in this pool have already been attempted!
        is_exhausted = True
        exhaustion_message = (
            f"You have attempted all {total_bank_count} available questions in this topic! "
            "Re-attempting recycled questions for practice. You can also reset your progress to start fresh."
        )
        # Fall back to recycling questions
        selected_raw = random.sample(
            all_matching_questions, min(req.question_count, len(all_matching_questions))
        )
    elif len(unattempted_pool) < req.question_count:
        # Fewer unattempted questions than requested
        is_exhausted = True
        exhaustion_message = (
            f"Only {len(unattempted_pool)} unattempted question(s) left in the bank! "
            f"Filling remainder from previously answered questions for a complete {min(req.question_count, total_bank_count)}-question session."
        )
        selected_raw = list(unattempted_pool)
        needed = min(req.question_count, total_bank_count) - len(selected_raw)
        already_used = [q for q in all_matching_questions if q.id in attempted_ids]
        if already_used:
            selected_raw.extend(random.sample(already_used, min(needed, len(already_used))))
    else:
        # We have plenty of unattempted questions!
        selected_raw = random.sample(unattempted_pool, req.question_count)

    # Fetch learner bookmarks
    bm_res = await db.execute(
        select(AcademyBookmark.question_id).where(
            AcademyBookmark.learner_id == req.learner_id
        )
    )
    bookmarked_ids = set(bm_res.scalars().all())

    # Convert to response items
    question_items = []
    for q in selected_raw:
        opts = None
        if q.options_json:
            try:
                opts = json.loads(q.options_json)
            except Exception:
                opts = None

        distractors = None
        if q.distractor_explanations_json:
            try:
                distractors = json.loads(q.distractor_explanations_json)
            except Exception:
                distractors = None

        # In Learn mode, reveal explanation immediately. In practice/timed, withhold until answer.
        reveal = req.mode == "learn"

        question_items.append(
            AcademyQuestionItem(
                id=q.id,
                subtopic_id=q.subtopic_id,
                topic_id=q.topic_id,
                unit_id=q.unit_id,
                subject_id=q.subject_id,
                question_text=q.question_text,
                question_type=q.question_type,
                options=opts,
                difficulty=q.difficulty,
                bloom_level=q.bloom_level,
                source_reference=q.source_reference,
                is_bookmarked=(q.id in bookmarked_ids),
                correct_answer=q.correct_answer if reveal else None,
                explanation=q.explanation if reveal else None,
                distractor_explanations=distractors if reveal else None,
            )
        )

    timed_seconds = (req.timed_limit_minutes * 60) if req.mode == "timed" and req.timed_limit_minutes else None

    return QuestionSessionResponse(
        session_id=session_id,
        mode=req.mode,
        total_requested=req.question_count,
        available_count=len(unattempted_pool),
        is_exhausted=is_exhausted,
        exhaustion_message=exhaustion_message,
        timed_limit_seconds=timed_seconds,
        questions=question_items,
    )


# ---------------------------------------------------------------------------
# Attempt Verification & Persistence
# ---------------------------------------------------------------------------

def _evaluate_answer(question_type: str, correct_ans: str, user_ans: str) -> bool:
    """Verifies user answer against correct answer based on question type."""
    q_type = question_type.lower()
    clean_user = user_ans.strip()
    clean_corr = correct_ans.strip()

    if q_type == "mcq":
        # Check single letter equality (e.g. 'A' == 'A' or 'Option A')
        if clean_user.upper() == clean_corr.upper():
            return True
        if clean_user.upper().startswith(clean_corr.upper() + ":"):
            return True
        if clean_user.upper().startswith(clean_corr.upper() + ")"):
            return True
        return False

    elif q_type == "true_false":
        return clean_user.lower() == clean_corr.lower()

    elif q_type == "short_answer":
        # Check containment of core concepts or significant token overlap
        u_lower = clean_user.lower()
        c_lower = clean_corr.lower()
        if u_lower in c_lower or c_lower in u_lower:
            return True
        # Compare key words
        c_tokens = set(c_lower.split())
        u_tokens = set(u_lower.split())
        overlap = c_tokens.intersection(u_tokens)
        return len(overlap) >= max(1, len(c_tokens) // 2)

    return clean_user.lower() == clean_corr.lower()


async def submit_attempt(db: AsyncSession, req: SubmitAttemptRequest) -> Optional[SubmitAttemptResponse]:
    """Records an attempt in the persistent database, evaluates correctness, and returns feedback."""
    q_res = await db.execute(select(AcademyQuestion).where(AcademyQuestion.id == req.question_id))
    q = q_res.scalar_one_or_none()
    if not q:
        return None

    is_correct = _evaluate_answer(q.question_type, q.correct_answer, req.selected_answer)

    attempt_id = str(uuid.uuid4())
    attempt = AcademyLearnerAttempt(
        id=attempt_id,
        learner_id=req.learner_id,
        question_id=q.id,
        subject_id=q.subject_id,
        topic_id=q.topic_id,
        subtopic_id=q.subtopic_id,
        selected_answer=req.selected_answer,
        is_correct=is_correct,
        mode=req.mode,
        duration_seconds=req.duration_seconds,
        attempted_at=datetime.now(timezone.utc),
    )
    db.add(attempt)
    await db.commit()

    # Distractor explanations
    distractors = None
    if q.distractor_explanations_json:
        try:
            distractors = json.loads(q.distractor_explanations_json)
        except Exception:
            distractors = None

    # Compute updated stats for learner in this subtopic
    stats_res = await db.execute(
        select(
            func.count(AcademyLearnerAttempt.id),
            func.sum(case((AcademyLearnerAttempt.is_correct == True, 1), else_=0)),
        ).where(
            AcademyLearnerAttempt.learner_id == req.learner_id,
            AcademyLearnerAttempt.subtopic_id == q.subtopic_id,
        )
    )
    total_att, total_cor = stats_res.first() or (1, 1 if is_correct else 0)
    total_att = total_att or 1
    total_cor = total_cor or 0

    return SubmitAttemptResponse(
        attempt_id=attempt_id,
        question_id=q.id,
        is_correct=is_correct,
        correct_answer=q.correct_answer,
        explanation=q.explanation,
        distractor_explanations=distractors,
        learner_stats={
            "subtopic_attempts": total_att,
            "subtopic_correct": total_cor,
            "subtopic_accuracy": round((total_cor / total_att) * 100, 1),
        },
    )


# ---------------------------------------------------------------------------
# Bookmarks & Mistake Notebook
# ---------------------------------------------------------------------------

async def toggle_bookmark(db: AsyncSession, learner_id: str, question_id: str) -> bool:
    """Toggles bookmark status of a question for learner."""
    res = await db.execute(
        select(AcademyBookmark).where(
            AcademyBookmark.learner_id == learner_id,
            AcademyBookmark.question_id == question_id,
        )
    )
    bm = res.scalar_one_or_none()
    if bm:
        await db.delete(bm)
        await db.commit()
        return False
    else:
        new_bm = AcademyBookmark(
            id=str(uuid.uuid4()),
            learner_id=learner_id,
            question_id=question_id,
            created_at=datetime.now(timezone.utc),
        )
        db.add(new_bm)
        await db.commit()
        return True


async def get_revision_questions(
    db: AsyncSession, learner_id: str, filter_type: str = "all"
) -> List[AcademyQuestionItem]:
    """
    Returns questions from the Mistake Notebook (is_correct == False)
    or Bookmarks for revision.
    """
    target_qids: Set[str] = set()

    if filter_type in ("all", "mistakes"):
        mistakes_res = await db.execute(
            select(AcademyLearnerAttempt.question_id).where(
                AcademyLearnerAttempt.learner_id == learner_id,
                AcademyLearnerAttempt.is_correct == False,  # noqa: E712
            )
        )
        target_qids.update(mistakes_res.scalars().all())

    if filter_type in ("all", "bookmarks"):
        bookmarks_res = await db.execute(
            select(AcademyBookmark.question_id).where(
                AcademyBookmark.learner_id == learner_id
            )
        )
        target_qids.update(bookmarks_res.scalars().all())

    if not target_qids:
        return []

    # Fetch bookmark set
    bm_res = await db.execute(
        select(AcademyBookmark.question_id).where(AcademyBookmark.learner_id == learner_id)
    )
    bookmarked_ids = set(bm_res.scalars().all())

    qs_res = await db.execute(
        select(AcademyQuestion).where(AcademyQuestion.id.in_(list(target_qids)))
    )
    questions = qs_res.scalars().all()

    items = []
    for q in questions:
        opts = None
        if q.options_json:
            try:
                opts = json.loads(q.options_json)
            except Exception:
                opts = None

        distractors = None
        if q.distractor_explanations_json:
            try:
                distractors = json.loads(q.distractor_explanations_json)
            except Exception:
                distractors = None

        items.append(
            AcademyQuestionItem(
                id=q.id,
                subtopic_id=q.subtopic_id,
                topic_id=q.topic_id,
                unit_id=q.unit_id,
                subject_id=q.subject_id,
                question_text=q.question_text,
                question_type=q.question_type,
                options=opts,
                difficulty=q.difficulty,
                bloom_level=q.bloom_level,
                source_reference=q.source_reference,
                is_bookmarked=(q.id in bookmarked_ids),
                correct_answer=q.correct_answer,
                explanation=q.explanation,
                distractor_explanations=distractors,
            )
        )
    return items


# ---------------------------------------------------------------------------
# History Reset & Analytics
# ---------------------------------------------------------------------------

async def reset_learner_history(
    db: AsyncSession, learner_id: str, scope: str = "all"
) -> ResetHistoryResponse:
    """Clears attempt history for learner, resetting the non-repetition lock."""
    stmt = delete(AcademyLearnerAttempt).where(AcademyLearnerAttempt.learner_id == learner_id)

    if scope != "all":
        # Check if scope matches a subject_id or topic_id
        if scope in ("genai", "edge", "cv", "bigdata"):
            stmt = stmt.where(AcademyLearnerAttempt.subject_id == scope)
        else:
            stmt = stmt.where(AcademyLearnerAttempt.topic_id == scope)

    res = await db.execute(stmt)
    cleared = res.rowcount
    await db.commit()

    return ResetHistoryResponse(
        success=True,
        cleared_attempts=cleared,
        message=f"Successfully reset practice history for scope '{scope}'. {cleared} attempt record(s) cleared.",
    )


async def get_learner_analytics(db: AsyncSession, learner_id: str) -> LearnerAnalyticsResponse:
    """Computes comprehensive learning analytics for learner."""
    # Total attempted and correct
    totals_res = await db.execute(
        select(
            func.count(AcademyLearnerAttempt.id),
            func.sum(case((AcademyLearnerAttempt.is_correct == True, 1), else_=0)),
        ).where(AcademyLearnerAttempt.learner_id == learner_id)
    )
    tot_attempts, tot_correct = totals_res.first() or (0, 0)
    tot_attempts = tot_attempts or 0
    tot_correct = tot_correct or 0
    acc = round((tot_correct / tot_attempts) * 100, 1) if tot_attempts > 0 else 0.0

    # Bookmarks count
    bm_count_res = await db.execute(
        select(func.count(AcademyBookmark.id)).where(AcademyBookmark.learner_id == learner_id)
    )
    bm_count = bm_count_res.scalar() or 0

    # Mistake count (unique questions where is_correct == False)
    mistake_res = await db.execute(
        select(func.count(func.distinct(AcademyLearnerAttempt.question_id))).where(
            AcademyLearnerAttempt.learner_id == learner_id,
            AcademyLearnerAttempt.is_correct == False,  # noqa: E712
        )
    )
    mistake_count = mistake_res.scalar() or 0

    # Subject breakdown
    subjects_res = await db.execute(select(AcademySubject).order_by(AcademySubject.order_idx))
    subject_mastery = []

    for s in subjects_res.scalars().all():
        s_res = await db.execute(
            select(
                func.count(AcademyLearnerAttempt.id),
                func.sum(case((AcademyLearnerAttempt.is_correct == True, 1), else_=0)),
            ).where(
                AcademyLearnerAttempt.learner_id == learner_id,
                AcademyLearnerAttempt.subject_id == s.id,
            )
        )
        s_att, s_cor = s_res.first() or (0, 0)
        s_att = s_att or 0
        s_cor = s_cor or 0
        s_acc = round((s_cor / s_att) * 100, 1) if s_att > 0 else 0.0

        subject_mastery.append(
            {
                "subject_id": s.id,
                "name": s.name,
                "attempted": s_att,
                "correct": s_cor,
                "accuracy": s_acc,
            }
        )

    # Weak topics (< 60% accuracy with at least 2 attempts)
    weak_res = await db.execute(
        select(
            AcademyLearnerAttempt.topic_id,
            func.count(AcademyLearnerAttempt.id).label("attempts"),
            func.sum(case((AcademyLearnerAttempt.is_correct == True, 1), else_=0)).label("correct"),
        )
        .where(AcademyLearnerAttempt.learner_id == learner_id)
        .group_by(AcademyLearnerAttempt.topic_id)
        .having(func.count(AcademyLearnerAttempt.id) >= 2)
    )

    weak_topics = []
    for topic_id, att, cor in weak_res.all():
        att = att or 0
        cor = cor or 0
        topic_acc = round((cor / att) * 100, 1) if att > 0 else 0.0
        if topic_acc < 60.0:
            # Fetch topic title
            t_obj = await db.execute(select(AcademyTopic).where(AcademyTopic.id == topic_id))
            top = t_obj.scalar_one_or_none()
            weak_topics.append(
                {
                    "topic_id": topic_id,
                    "title": top.title if top else topic_id,
                    "attempts": att,
                    "accuracy": topic_acc,
                }
            )

    return LearnerAnalyticsResponse(
        learner_id=learner_id,
        total_attempted=tot_attempts,
        total_correct=tot_correct,
        accuracy_percentage=acc,
        bookmarked_count=bm_count,
        mistake_count=mistake_count,
        subject_mastery=subject_mastery,
        weak_topics=weak_topics,
    )
