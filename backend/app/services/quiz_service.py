"""
services/quiz_service.py — Bridge between FastAPI and GenQuiz QuizGenerator engine.

Supports:
- Asynchronous non-blocking execution via worker threads (asyncio.to_thread).
- Single-flight GPU concurrency lock for local model inference.
- Real-time Server-Sent Events (SSE) streaming via asyncio.Queue.
- SQLite persistence of generated quizzes and questions.
- Reusing the existing DatasetManager, LLMService, and QuizGenerator without duplication.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from assessment_config import CanonicalAssessmentConfig
from prompt_interpreter import interpret_user_prompt

# ── Import existing GenQuiz modules from project root ────────────────────────
_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from dataset import DatasetManager  # noqa: E402
from llm_service import LLMService  # noqa: E402
from pdf_processor import extract_text_from_pdf  # noqa: E402
from quiz_generator import GeneratedQuiz, QuizGenerator, TopicMismatchError  # noqa: E402

from ..config import settings
from ..models import Attempt, Document, Quiz
from ..schemas.quiz import (
    QuestionEditItem,
    QuestionEditRequest,
    QuestionEditResponse,
    QuizContinueRequest,
    QuizDetailResponse,
    QuizGenerateRequest,
    QuizSummaryResponse,
)
from quiz_generator import (
    GeneratedQuestion,
    UNSUPPORTED_AUTHOR_REGEX,
    IRRELEVANT_FILE_FORMAT_REGEX,
    validate_question_answer_alignment,
)
from pdf_processor import prioritize_topic_passages
import answer_verifier
import local_model_service

# ── Concurrency & Resource Protections ────────────────────────────────────────
# Serializes local model GPU inference to prevent RTX 4050 6GB VRAM exhaustion.
_local_gpu_lock = asyncio.Lock()

# Cached DatasetManager instance (loads genquiz_dataset.csv once).
_DATASET_MANAGER: Optional[DatasetManager] = None


def get_dataset_manager() -> DatasetManager:
    global _DATASET_MANAGER
    if _DATASET_MANAGER is None:
        csv_file = str(settings.project_root / "genquiz_dataset.csv")
        # Live RAG/LLM generation only uses the CSV for optional few-shot formatting examples;
        # cloud deployments (e.g. Render) omit the gitignored seed CSV, so degrade gracefully.
        _DATASET_MANAGER = DatasetManager(csv_file, allow_missing=True)
    return _DATASET_MANAGER


def build_canonical_config(
    req: QuizGenerateRequest,
    delivery_mode: str = "direct",
    document_topics: Optional[List[str]] = None,
) -> CanonicalAssessmentConfig:
    """
    Builds the single canonical assessment configuration object for a generation request.
    Interprets natural-language prompt nuances and enforces authoritative structured controls.
    """
    raw_prompt = req.user_prompt or req.prompt
    interp = interpret_user_prompt(
        prompt_text=raw_prompt,
        current_count=req.question_count or 5,
        current_difficulty=req.difficulty or "Medium",
        current_types=req.question_types or ["MCQ"],
        document_topics=document_topics,
    )
    sel_topics = list(dict.fromkeys((req.selected_topics or []) + interp.get("focus_topics", [])))
    excl_topics = list(dict.fromkeys((req.excluded_topics or []) + interp.get("excluded_topics", [])))

    # Determine type allocation: preserve itemized distribution if compatible with configured types
    prompt_dist = getattr(req, "type_distribution", None) or interp.get("question_type_distribution") or {}
    type_alloc = {}
    if prompt_dist and (not req.question_types or req.question_types == ["MCQ"] or set(prompt_dist.keys()) - set(req.question_types or [])):
        cfg_types = list(prompt_dist.keys())
        type_alloc = dict(prompt_dist)
    else:
        cfg_types = list(req.question_types or ["MCQ"])
        if prompt_dist:
            valid_part = {k: v for k, v in prompt_dist.items() if k in cfg_types and v > 0}
            if valid_part:
                type_alloc = valid_part

    # Ensure requested_count aligns with prompt_count or itemized distribution sum if specified
    req_count = interp.get("prompt_count") or req.question_count or 5
    if prompt_dist and sum(prompt_dist.values()) > 0:
        req_count = sum(prompt_dist.values())

    return CanonicalAssessmentConfig(
        document_id=req.document_id,
        requested_count=req_count,
        selected_question_types=cfg_types,
        difficulty=req.difficulty or "Medium",
        provider=req.provider or "local",
        user_prompt=raw_prompt,
        selected_topics=sel_topics,
        excluded_topics=excl_topics,
        delivery_mode=delivery_mode,
        type_allocation=type_alloc,
        interpreted_topic=req.topic or interp.get("topic") or "General PDF Content",
        interpreted_focus=interp.get("focus_topics", []),
        interpreted_exclusions=interp.get("excluded_topics", []),
        interpreted_style=interp.get("pedagogical_style", "conceptual"),
        interpreted_cognitive_level=interp.get("cognitive_level", "Understand"),
        interpreted_source_scope=interp.get("source_scope"),
        interpreted_ambiguities=interp.get("unresolved_ambiguities", []),
        interpreted_confidence=interp.get("confidence", 1.0),
        prompt_mentioned_count=interp.get("prompt_count"),
        prompt_mentioned_difficulty=interp.get("prompt_difficulty"),
        prompt_mentioned_types=interp.get("prompt_types", []),
        detected_conflicts=interp.get("conflicts", []),
    )


def build_effective_prompt(
    prompt: Optional[str],
    question_count: int,
    difficulty: str,
    question_types: List[str],
    topic: Optional[str],
) -> str:
    """
    Constructs an unambiguous prompt directive combining user instructions
    with authoritative settings.
    """
    types_str = ", ".join(question_types) if question_types else "MCQ"
    topic_str = topic.strip() if (topic and topic.strip()) else "General PDF Content"

    if prompt and prompt.strip():
        text = prompt.strip()
        return (
            f"{text}\n\n"
            f"[Authoritative Configuration: Topic: {topic_str} | "
            f"Count: {question_count} | Difficulty: {difficulty} | Types: {types_str}]"
        )

    return (
        f"Generate {question_count} questions about {topic_str}. "
        f"Include {types_str}. "
        f"Use {difficulty.lower()} difficulty and provide correct answers and explanations."
    )


class DocumentNotFoundError(Exception):
    """Raised when the requested document_id is not in the database."""
    pass


class InvalidDocumentContentError(Exception):
    """Raised when the stored document is corrupt or has 0 readable pages."""
    pass


class QuizNotFoundError(Exception):
    """Raised when the requested quiz_id is not in SQLite."""
    pass


# In-memory document extraction cache to eliminate redundant PyMuPDF disk re-reads
_EXTRACTED_DOC_CACHE: Dict[str, Dict[str, Any]] = {}


async def _load_document_data(
    document_id: str,
    db: AsyncSession,
) -> Tuple[Document, Dict[str, Any]]:
    """Loads document record from SQLite and extracts text from saved PDF file (cached)."""
    stmt = select(Document).where(Document.id == document_id)
    doc = (await db.execute(stmt)).scalars().first()
    if not doc:
        raise DocumentNotFoundError(f"Document '{document_id}' not found.")

    if document_id in _EXTRACTED_DOC_CACHE:
        return doc, _EXTRACTED_DOC_CACHE[document_id]

    pdf_full_path = settings.uploads_dir.parent / doc.pdf_path if doc.pdf_path else None
    if not pdf_full_path or not pdf_full_path.exists():
        pdf_full_path = settings.uploads_dir / f"{document_id}.pdf"

    if not pdf_full_path.exists():
        raise DocumentNotFoundError(f"PDF source file for document '{document_id}' is missing on disk.")

    pdf_data = await asyncio.to_thread(extract_text_from_pdf, str(pdf_full_path))
    if not pdf_data.get("is_valid"):
        raise InvalidDocumentContentError(
            pdf_data.get("error_message") or "Document could not be processed as readable PDF."
        )

    _EXTRACTED_DOC_CACHE[document_id] = pdf_data
    return doc, pdf_data


async def _load_multi_document_data(
    document_ids: List[str],
    db: AsyncSession,
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Loads one or more document records from SQLite and creates an integrated multi-document
    structure preserving document-level metadata, page numbers, and filenames.
    """
    clean_ids = list(dict.fromkeys(d for d in document_ids if d and str(d).strip()))
    if not clean_ids:
        raise DocumentNotFoundError("No valid document IDs provided.")

    docs: List[Document] = []
    pdf_datas: List[Dict[str, Any]] = []

    for d_id in clean_ids:
        doc, p_data = await _load_document_data(d_id, db)
        docs.append(doc)
        pdf_datas.append(p_data)

    if len(docs) == 1:
        return docs, pdf_datas[0]

    # Composite multi-document fusion
    fused_pages: List[Dict[str, Any]] = []
    total_pages = 0
    doc_names = [d.filename for d in docs]

    for d_idx, (doc, p_data) in enumerate(zip(docs, pdf_datas), start=1):
        raw_pages = p_data.get("page_texts") or []
        if isinstance(raw_pages, dict):
            p_list = [{"page": k, "text": v} for k, v in sorted(raw_pages.items())]
        else:
            p_list = list(raw_pages)

        for p_item in p_list:
            fused_pages.append({
                "page": p_item.get("page"),
                "text": p_item.get("text", ""),
                "char_count": p_item.get("char_count", len(p_item.get("text", ""))),
                "doc_name": doc.filename,
                "doc_id": doc.id,
                "doc_index": d_idx,
            })
        total_pages += len(p_list)

    composite_pdf_data = {
        "is_valid": True,
        "is_multi_doc": True,
        "documents": [
            {"document_id": doc.id, "filename": doc.filename, "page_count": doc.page_count}
            for doc in docs
        ],
        "doc_names": doc_names,
        "total_pages": total_pages,
        "page_count": total_pages,
        "page_texts": fused_pages,
        "has_page_numbers": True,
        "text": "\n\n".join(p["text"] for p in fused_pages[:25]),
        "preview": fused_pages[0]["text"][:600] if fused_pages else "",
        "original_char_count": sum(d.char_count for d in docs),
        "final_char_count": sum(d.char_count for d in docs),
    }

    return docs, composite_pdf_data


def _serialize_quiz_response(
    quiz_row: Quiz,
    quiz_payload: GeneratedQuiz,
) -> QuizDetailResponse:
    """Helper to assemble QuizDetailResponse from Quiz ORM row and GeneratedQuiz object."""
    q_types: List[str] = []
    if quiz_row.question_types:
        q_types = [t.strip() for t in quiz_row.question_types.split(",") if t.strip()]

    val_cnt = len(quiz_payload.questions)
    rej_cnt = getattr(quiz_payload, "rejected_count", None)
    if rej_cnt is None:
        rej_cnt = len(getattr(quiz_payload, "validation_notes", []) or [])
    req_cnt = getattr(quiz_payload, "requested_count", None) or quiz_row.question_count or val_cnt
    gen_cnt = getattr(quiz_payload, "generated_count", None) or (val_cnt + rej_cnt)
    dup_cnt = getattr(quiz_payload, "duplicate_count", None) or 0
    final_cnt = val_cnt
    gen_status = getattr(quiz_payload, "delivery_status", None) or quiz_row.delivery_status or "complete"
    rem_cnt = getattr(quiz_payload, "remaining_count", None)
    if rem_cnt is None:
        rem_cnt = max(0, req_cnt - final_cnt)
    can_cont = getattr(quiz_payload, "can_continue", None)
    if can_cont is None:
        can_cont = (gen_status == "partial" or rem_cnt > 0)
    deliv_reason = getattr(quiz_payload, "delivery_reason", None)

    return QuizDetailResponse(
        quiz_id=quiz_row.id,
        document_id=quiz_row.document_id,
        quiz_type=quiz_row.quiz_type,
        title=quiz_payload.title or quiz_row.title,
        topic=quiz_payload.topic or quiz_row.topic,
        difficulty=quiz_payload.difficulty or quiz_row.difficulty,
        question_count=len(quiz_payload.questions),
        user_prompt=quiz_row.user_prompt,
        question_types=q_types,
        provider=quiz_row.provider or "local",
        model=quiz_row.model,
        delivery_status=quiz_row.delivery_status,
        generation_duration_s=quiz_row.generation_duration_s,
        created_at=quiz_row.created_at or datetime.now(timezone.utc),
        questions=quiz_payload.questions,
        requested_count=req_cnt,
        generated_count=gen_cnt,
        validated_count=val_cnt,
        rejected_count=rej_cnt,
        duplicate_count=dup_cnt,
        final_question_count=final_cnt,
        generation_status=gen_status,
        remaining_count=rem_cnt,
        can_continue=can_cont,
        delivery_reason=deliv_reason,
        source_grounding=quiz_payload.source_grounding,
        dataset_example_ids=quiz_payload.dataset_example_ids,
        is_demo_mode=quiz_payload.is_demo_mode,
        generation_note=quiz_payload.generation_note,
        topic_warning=quiz_payload.topic_warning,
        validation_notes=quiz_payload.validation_notes,
        selected_sections=quiz_payload.selected_sections,
        topic_coverage=quiz_payload.topic_coverage,
        missing_topics=quiz_payload.missing_topics,
        config_snapshot=getattr(quiz_payload, "config_snapshot", None),
        detected_conflicts=getattr(quiz_payload, "detected_conflicts", []) or [],
        type_allocation=getattr(quiz_payload, "type_allocation", {}) or {},
        assessment_spec=getattr(quiz_payload, "assessment_spec", None),
        slot_allocations=getattr(quiz_payload, "slot_allocations", None),
        missing_slots=getattr(quiz_payload, "missing_slots", None),
        document_ids=getattr(quiz_payload, "source_documents", None) or [quiz_row.document_id],
        document_names=getattr(quiz_payload, "document_names", None) or [],
    )


# ---------------------------------------------------------------------------
# Direct (Non-Streaming) Generation Service
# ---------------------------------------------------------------------------

async def generate_quiz_direct(
    req: QuizGenerateRequest,
    db: AsyncSession,
) -> QuizDetailResponse:
    """
    Executes quiz generation synchronously in a thread pool and persists the result.
    Protects local GPU inference with _local_gpu_lock.
    """
    target_doc_ids = req.document_ids or ([req.document_id] if req.document_id else [])
    docs, pdf_data = await _load_multi_document_data(target_doc_ids, db)
    doc = docs[0]

    from diagnostic import extract_document_topics
    try:
        doc_topics = extract_document_topics(pdf_data)
    except Exception:
        doc_topics = []

    canonical_config = build_canonical_config(req, delivery_mode="direct", document_topics=doc_topics)

    effective_prompt = build_effective_prompt(
        prompt=canonical_config.user_prompt,
        question_count=canonical_config.requested_count,
        difficulty=canonical_config.difficulty,
        question_types=canonical_config.selected_question_types,
        topic=canonical_config.interpreted_topic,
    )

    dm = get_dataset_manager()
    llm = LLMService(provider=canonical_config.provider)

    is_local = (canonical_config.provider == "local")
    t0 = time.perf_counter()

    def _run_generator() -> GeneratedQuiz:
        generator = QuizGenerator(dataset_manager=dm, llm_service=llm)
        return generator.generate_quiz(
            pdf_text_or_dict=pdf_data,
            user_prompt=effective_prompt,
            force_demo=(canonical_config.provider == "demo"),
            config=canonical_config,
        )

    if is_local:
        async with _local_gpu_lock:
            quiz_obj: GeneratedQuiz = await asyncio.to_thread(_run_generator)
    else:
        quiz_obj = await asyncio.to_thread(_run_generator)

    quiz_obj.source_documents = [d.id for d in docs]
    quiz_obj.document_names = [d.filename for d in docs]
    for q in quiz_obj.questions:
        if not getattr(q, "source_document", None) and len(docs) == 1:
            q.source_document = docs[0].filename
    if quiz_obj.assessment_spec:
        quiz_obj.assessment_spec["document_ids"] = [d.id for d in docs]
        quiz_obj.assessment_spec["document_names"] = [d.filename for d in docs]

    dur = round(time.perf_counter() - t0, 3)

    target_count = canonical_config.requested_count
    actual_count = len(quiz_obj.questions)
    delivery_status = "complete" if actual_count >= target_count else "partial"

    quiz_id = str(uuid.uuid4())
    types_csv = ", ".join(canonical_config.selected_question_types)

    # Persist in SQLite
    quiz_row = Quiz(
        id=quiz_id,
        document_id=doc.id,
        quiz_type="standard",
        title=quiz_obj.title or "Generated Quiz",
        topic=quiz_obj.topic or canonical_config.interpreted_topic or "General",
        difficulty=quiz_obj.difficulty or canonical_config.difficulty,
        question_count=actual_count,
        user_prompt=canonical_config.user_prompt,
        question_types=types_csv,
        provider=canonical_config.provider,
        model=getattr(llm, "model", None),
        delivery_status=delivery_status,
        generation_duration_s=dur,
        quiz_payload=quiz_obj.model_dump_json(),
    )
    db.add(quiz_row)
    await db.commit()
    await db.refresh(quiz_row)

    return _serialize_quiz_response(quiz_row, quiz_obj)


# ---------------------------------------------------------------------------
# Real-Time SSE Streaming Generation Service
# ---------------------------------------------------------------------------

async def generate_quiz_stream(
    req: QuizGenerateRequest,
    db: AsyncSession,
) -> AsyncGenerator[str, None]:
    """
    Generates a quiz while streaming real-time Server-Sent Events.

    Emits:
      - generation_started
      - document_processing
      - retrieval_completed
      - model_loading
      - generating_questions
      - validating_questions
      - question_completed
      - generation_completed
      - generation_failed (on error)
    """
    quiz_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    # Pre-load document topics for intent interpretation if possible
    from diagnostic import extract_document_topics

    def _sse(event_name: str, data: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

    # 1. Stage: Preparing source document
    try:
        target_doc_ids = req.document_ids or ([req.document_id] if req.document_id else [])
        docs, pdf_data = await _load_multi_document_data(target_doc_ids, db)
        doc = docs[0]
    except Exception as exc:
        yield _sse("generation_failed", {
            "quiz_id": quiz_id,
            "stage": "preparing_document",
            "error": str(exc),
        })
        return

    try:
        doc_topics = extract_document_topics(pdf_data)
        sections_found = len(doc_topics)
    except Exception:
        doc_topics = []
        sections_found = 1

    canonical_config = build_canonical_config(req, delivery_mode="stream", document_topics=doc_topics)
    target_count = canonical_config.requested_count
    effective_prompt = build_effective_prompt(
        prompt=canonical_config.user_prompt,
        question_count=canonical_config.requested_count,
        difficulty=canonical_config.difficulty,
        question_types=canonical_config.selected_question_types,
        topic=canonical_config.interpreted_topic,
    )

    # 1. Event: generation_started with canonical config metadata
    yield _sse("generation_started", {
        "quiz_id": quiz_id,
        "document_id": req.document_id,
        "prompt": canonical_config.user_prompt,
        "target_count": target_count,
        "difficulty": canonical_config.difficulty,
        "question_types": canonical_config.selected_question_types,
        "type_allocation": canonical_config.type_allocation,
        "detected_conflicts": canonical_config.detected_conflicts,
        "provider": canonical_config.provider,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    # 2. Event: document_processing (Stage 1: Preparing source document)
    yield _sse("document_processing", {
        "quiz_id": quiz_id,
        "stage": "preparing_document",
        "stage_index": 1,
        "stage_name": "Preparing source document",
        "document_id": doc.id,
        "filename": doc.filename,
        "page_count": doc.page_count,
        "char_count": doc.char_count,
    })

    # 3. Event: retrieval_completed (Stage 2: Retrieving relevant content)
    yield _sse("retrieval_completed", {
        "quiz_id": quiz_id,
        "stage": "retrieving_content",
        "stage_index": 2,
        "stage_name": "Retrieving relevant content",
        "sections_found": sections_found,
        "topic": canonical_config.interpreted_topic,
        "focus_topics": canonical_config.interpreted_focus,
        "excluded_topics": canonical_config.interpreted_exclusions,
    })



    # 4. Event: model_loading (if local model)
    dm = get_dataset_manager()
    llm = LLMService(provider=req.provider)

    if req.provider == "local":
        yield _sse("model_loading", {
            "quiz_id": quiz_id,
            "provider": "local",
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "mode": "BF16 in-memory LoRA merged",
        })

    # Thread-safe queue for bridge communication from worker thread to async generator
    queue: asyncio.Queue[Optional[Tuple[str, Dict[str, Any]]]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def sync_progress_callback(
        current: int = 0,
        total: int = 0,
        msg: str = "",
        stage: str = "progress",
        **extra: Any,
    ) -> None:
        """Invoked by QuizGenerator / local_model_service during active generation."""
        # Map internal engine stages to external SSE event contracts adhering to 7 stages
        event_name = "generating_questions"
        stage_index = 3
        stage_name = "Generating questions"

        if stage == "validated":
            event_name = "question_completed"
            stage_index = 4
            stage_name = "Validating question types and answers"
        elif stage in ("validating", "retry", "failed"):
            event_name = "validating_questions"
            stage_index = 4
            stage_name = "Validating question types and answers"
        elif stage == "grounding":
            event_name = "checking_grounding"
            stage_index = 5
            stage_name = "Checking source grounding"
        elif stage == "dedup":
            event_name = "removing_duplicates"
            stage_index = 6
            stage_name = "Removing duplicates"
        elif stage == "saving":
            event_name = "saving_assessment"
            stage_index = 7
            stage_name = "Saving assessment"
        elif stage == "error":
            event_name = "generation_failed"

        event_data = {
            "quiz_id": quiz_id,
            "stage": stage,
            "stage_index": stage_index,
            "stage_name": stage_name,
            "current": current,
            "total": total or target_count,
            "message": msg,
            "question_num": extra.get("question_num", current),
            "qtype": extra.get("qtype"),
            **{k: v for k, v in extra.items() if k not in ("question_num", "qtype")},
        }
        loop.call_soon_threadsafe(queue.put_nowait, (event_name, event_data))

    def _run_in_worker_thread() -> Tuple[Optional[GeneratedQuiz], Optional[Exception]]:
        try:
            generator = QuizGenerator(dataset_manager=dm, llm_service=llm)
            result = generator.generate_quiz(
                pdf_text_or_dict=pdf_data,
                user_prompt=effective_prompt,
                force_demo=(canonical_config.provider == "demo"),
                progress_callback=sync_progress_callback,
                config=canonical_config,
            )
            return result, None
        except Exception as exc:
            return None, exc

    # Start generation in worker thread
    async def _worker_task_coro():
        try:
            if req.provider == "local":
                async with _local_gpu_lock:
                    res, err = await asyncio.to_thread(_run_in_worker_thread)
            else:
                res, err = await asyncio.to_thread(_run_in_worker_thread)
            return res, err
        finally:
            # Signal consumer queue that worker is done
            loop.call_soon_threadsafe(queue.put_nowait, None)

    task = asyncio.create_task(_worker_task_coro())

    # Stream callback events from queue as they arrive
    while True:
        item = await queue.get()
        if item is None:
            break
        ev_name, ev_payload = item
        yield _sse(ev_name, ev_payload)

    # Await worker task result
    quiz_obj, error = await task

    if quiz_obj:
        quiz_obj.source_documents = [d.id for d in docs]
        quiz_obj.document_names = [d.filename for d in docs]
        for q in quiz_obj.questions:
            if not getattr(q, "source_document", None) and len(docs) == 1:
                q.source_document = docs[0].filename
        if quiz_obj.assessment_spec:
            quiz_obj.assessment_spec["document_ids"] = [d.id for d in docs]
            quiz_obj.assessment_spec["document_names"] = [d.filename for d in docs]

    if error or not quiz_obj:
        yield _sse("generation_failed", {
            "quiz_id": quiz_id,
            "stage": "generation",
            "error": str(error or "Generation returned no quiz"),
        })
        return

    # Persist completed quiz in SQLite (Stage 7: Saving assessment)
    dur = round(time.perf_counter() - t0, 3)
    actual_count = len(quiz_obj.questions)
    delivery_status = "complete" if actual_count >= target_count else "partial"
    types_csv = ", ".join(canonical_config.selected_question_types)

    quiz_row = Quiz(
        id=quiz_id,
        document_id=doc.id,
        quiz_type="standard",
        title=quiz_obj.title or "Generated Quiz",
        topic=quiz_obj.topic or canonical_config.interpreted_topic or "General",
        difficulty=quiz_obj.difficulty or canonical_config.difficulty,
        question_count=actual_count,
        user_prompt=canonical_config.user_prompt,
        question_types=types_csv,
        provider=canonical_config.provider,
        model=getattr(llm, "model", None),
        delivery_status=delivery_status,
        generation_duration_s=dur,
        quiz_payload=quiz_obj.model_dump_json(),
    )
    db.add(quiz_row)
    await db.commit()
    await db.refresh(quiz_row)

    resp_schema = _serialize_quiz_response(quiz_row, quiz_obj)

    # 5. Event: generation_completed
    yield _sse("generation_completed", {
        "quiz_id": quiz_id,
        "document_id": doc.id,
        "requested_count": target_count,
        "delivered_count": actual_count,
        "delivery_status": delivery_status,
        "duration_s": dur,
        "quiz": resp_schema.model_dump(mode="json"),
    })


# ---------------------------------------------------------------------------
# Quiz Retrieval Services
# ---------------------------------------------------------------------------

async def get_quiz_by_id(quiz_id: str, db: AsyncSession) -> Optional[QuizDetailResponse]:
    """Retrieves a single quiz by UUID and deserializes its payload."""
    stmt = select(Quiz).where(Quiz.id == quiz_id)
    quiz_row = (await db.execute(stmt)).scalars().first()
    if not quiz_row:
        return None

    try:
        raw_dict = json.loads(quiz_row.quiz_payload)
        quiz_payload = GeneratedQuiz(**raw_dict)
    except Exception:
        # Fallback if payload cannot be deserialized cleanly
        quiz_payload = GeneratedQuiz(
            title=quiz_row.title,
            topic=quiz_row.topic,
            difficulty=quiz_row.difficulty,
            questions=[],
            source_grounding="Stored quiz payload",
        )

    return _serialize_quiz_response(quiz_row, quiz_payload)


async def get_quizzes_by_document(document_id: str, db: AsyncSession) -> List[QuizSummaryResponse]:
    """Lists all quizzes generated for a specific document."""
    stmt = select(Quiz).where(Quiz.document_id == document_id).order_by(Quiz.created_at.desc())
    quizzes = (await db.execute(stmt)).scalars().all()

    results: List[QuizSummaryResponse] = []
    for q in quizzes:
        rem_cnt = 0
        can_cont = False
        deliv_reason = None
        if q.quiz_payload:
            try:
                p_dict = json.loads(q.quiz_payload)
                req_c = p_dict.get("requested_count") or q.question_count
                rem_cnt = p_dict.get("remaining_count", max(0, req_c - q.question_count))
                can_cont = p_dict.get("can_continue", q.delivery_status == "partial")
                deliv_reason = p_dict.get("delivery_reason")
            except Exception:
                pass
        results.append(
            QuizSummaryResponse(
                quiz_id=q.id,
                document_id=q.document_id,
                quiz_type=q.quiz_type,
                title=q.title,
                topic=q.topic,
                difficulty=q.difficulty,
                question_count=q.question_count,
                provider=q.provider or "local",
                delivery_status=q.delivery_status,
                generation_duration_s=q.generation_duration_s,
                created_at=q.created_at,
                remaining_count=rem_cnt,
                can_continue=can_cont,
                delivery_reason=deliv_reason,
            )
        )
    return results


async def continue_quiz_generation(
    quiz_id: str,
    req: QuizContinueRequest,
    db: AsyncSession,
) -> QuizDetailResponse:
    """
    Resumes or tops up generation for a partially delivered quiz.
    Preserves all existing questions, prevents duplicates by passing existing questions
    as exclusions, allocates new questions across under-covered sections, and atomically updates SQLite.
    """
    stmt = select(Quiz).where(Quiz.id == quiz_id)
    quiz_row = (await db.execute(stmt)).scalars().first()
    if not quiz_row:
        raise QuizNotFoundError(f"Quiz '{quiz_id}' not found.")

    try:
        raw_dict = json.loads(quiz_row.quiz_payload)
        quiz_payload = GeneratedQuiz(**raw_dict)
    except Exception as err:
        raise RuntimeError(f"Failed to deserialize existing quiz payload: {err}")

    current_questions = list(quiz_payload.questions)
    existing_count = len(current_questions)
    original_requested = getattr(quiz_payload, "requested_count", None) or quiz_row.question_count or existing_count
    remaining = max(0, original_requested - existing_count)

    if req.additional_count is not None and req.additional_count > 0:
        target_additional = req.additional_count
    else:
        target_additional = remaining

    if target_additional <= 0:
        # Already complete or no additional questions requested
        return _serialize_quiz_response(quiz_row, quiz_payload)

    # Load document
    doc, pdf_data = await _load_document_data(quiz_row.document_id, db)

    # Exclude all existing questions to guarantee zero duplicates
    exclude_questions = [q.question for q in current_questions if getattr(q, "question", None)]

    # Determine missing question types and slots from immutable assessment specification
    orig_alloc = getattr(quiz_payload, "type_allocation", {}) or {}
    if not orig_alloc and getattr(quiz_payload, "assessment_spec", None):
        orig_alloc = quiz_payload.assessment_spec.get("type_allocation", {}) or {}

    current_counts: Dict[str, int] = {}
    for q in current_questions:
        current_counts[q.question_type] = current_counts.get(q.question_type, 0) + 1

    missing_type_counts: Dict[str, int] = {}
    for qtype, needed in orig_alloc.items():
        have = current_counts.get(qtype, 0)
        if have < needed:
            missing_type_counts[qtype] = needed - have

    # Fallback to configured question types if type_allocation was not itemized
    if not missing_type_counts:
        all_types = [t.strip() for t in quiz_row.question_types.split(",") if t.strip()] if quiz_row.question_types else ["MCQ"]
        missing_type_counts = CanonicalAssessmentConfig.allocate_types(target_additional, all_types)

    continue_types = list(missing_type_counts.keys())
    type_breakdown_str = ", ".join(f"{cnt} {qt}" for qt, cnt in missing_type_counts.items())

    effective_prompt = (
        f"Generate exactly {target_additional} questions ({type_breakdown_str}) on {quiz_row.topic or 'General PDF Content'}. "
        f"Use {quiz_row.difficulty.lower()} difficulty and provide correct answers and explanations."
    )

    dm = get_dataset_manager()
    llm = LLMService(provider=quiz_row.provider or "local")
    is_local = (quiz_row.provider == "local")
    t0 = time.perf_counter()

    continue_config = CanonicalAssessmentConfig(
        document_id=quiz_row.document_id,
        requested_count=target_additional,
        selected_question_types=continue_types,
        difficulty=quiz_row.difficulty,
        provider=quiz_row.provider or "local",
        user_prompt=f"Continue generating {target_additional} questions: {type_breakdown_str}.",
        interpreted_topic=quiz_row.topic or "General PDF Content",
        type_allocation=missing_type_counts,
    )

    def _run_generator() -> GeneratedQuiz:
        generator = QuizGenerator(dataset_manager=dm, llm_service=llm)
        return generator.generate_quiz(
            pdf_text_or_dict=pdf_data,
            user_prompt=effective_prompt,
            force_demo=(quiz_row.provider == "demo"),
            exclude_questions=exclude_questions,
            config=continue_config,
        )

    if is_local:
        async with _local_gpu_lock:
            new_quiz_obj = await asyncio.to_thread(_run_generator)
    else:
        new_quiz_obj = await asyncio.to_thread(_run_generator)

    extra_dur = round(time.perf_counter() - t0, 3)

    # Append new questions with sequential IDs and slot identities starting after existing questions
    for idx, new_q in enumerate(new_quiz_obj.questions, start=existing_count + 1):
        new_q.question_id = f"Q{idx}"
        new_q.slot_index = idx
        if not getattr(new_q, "expected_type", None):
            new_q.expected_type = new_q.question_type
        current_questions.append(new_q)

    # Update quiz payload
    quiz_payload.questions = current_questions
    new_total = len(current_questions)
    target_total = max(original_requested, existing_count + target_additional)
    quiz_payload.requested_count = target_total
    quiz_payload.final_question_count = new_total
    new_remaining = max(0, target_total - new_total)
    quiz_payload.remaining_count = new_remaining
    quiz_payload.can_continue = (new_remaining > 0)
    quiz_payload.delivery_status = "complete" if new_remaining == 0 else "partial"

    # Re-evaluate remaining missing slots
    if getattr(quiz_payload, "slot_allocations", None):
        deliv_types: Dict[str, int] = {}
        for q in current_questions:
            deliv_types[q.question_type] = deliv_types.get(q.question_type, 0) + 1
        rem_missing: List[Dict[str, Any]] = []
        for s_info in quiz_payload.slot_allocations:
            st = s_info["expected_type"]
            if deliv_types.get(st, 0) > 0:
                deliv_types[st] -= 1
            else:
                rem_missing.append(s_info)
        quiz_payload.missing_slots = rem_missing
    else:
        quiz_payload.missing_slots = []

    if new_remaining > 0:
        quiz_payload.delivery_reason = f"Delivered {new_total} grounded questions ({new_remaining} remaining)."
    else:
        quiz_payload.delivery_reason = None

    if new_quiz_obj.selected_sections:
        combined_secs = list(dict.fromkeys(quiz_payload.selected_sections + new_quiz_obj.selected_sections))
        quiz_payload.selected_sections = combined_secs

    # Update Quiz ORM record
    quiz_row.question_count = new_total
    quiz_row.delivery_status = quiz_payload.delivery_status
    if quiz_row.generation_duration_s is not None:
        quiz_row.generation_duration_s = round(quiz_row.generation_duration_s + extra_dur, 3)
    else:
        quiz_row.generation_duration_s = extra_dur
    quiz_row.quiz_payload = quiz_payload.model_dump_json()

    await db.commit()
    await db.refresh(quiz_row)

    return _serialize_quiz_response(quiz_row, quiz_payload)


async def edit_quiz_questions(
    quiz_id: str,
    req: QuestionEditRequest,
    db: AsyncSession,
) -> QuestionEditResponse:
    """
    Intelligent in-place question editing and replacement.
    
    1. Loads the target quiz transactionally.
    2. Identifies target questions (e.g. Q5, Q10) by ID or 1-based index.
    3. Rejects invalid question IDs (e.g. Q99) without altering the quiz.
    4. Retrieves only the necessary source passage contexts for the targets.
    5. Generates replacements only for the requested questions (using micro-batching
       or single-question generation), preserving untouched questions exactly.
    6. Validates replacements against grounding constraints (rejecting hallucinated
       authors, irrelevant file format questions, option duplicates, alignment errors).
    7. Atomically updates the quiz in SQLite and returns QuestionEditResponse.
    """
    t0 = time.perf_counter()
    stmt = select(Quiz).where(Quiz.id == quiz_id)
    quiz_row = (await db.execute(stmt)).scalars().first()
    if not quiz_row:
        raise QuizNotFoundError(f"Quiz '{quiz_id}' not found.")

    try:
        raw_dict = json.loads(quiz_row.quiz_payload)
        quiz_payload = GeneratedQuiz(**raw_dict)
    except Exception as err:
        raise RuntimeError(f"Failed to deserialize existing quiz payload: {err}")

    # Build mapping for question lookup (handles 'Q5', 'q5', '5', or question_id)
    id_to_idx: Dict[str, int] = {}
    for idx, q in enumerate(quiz_payload.questions):
        id_to_idx[str(q.question_id).strip().lower()] = idx
        id_to_idx[f"q{idx + 1}"] = idx
        id_to_idx[str(idx + 1)] = idx

    resolved_indices: List[int] = []
    for target in req.target_question_ids:
        t_clean = str(target).strip().lower()
        if t_clean in id_to_idx:
            resolved_indices.append(id_to_idx[t_clean])
        else:
            raise ValueError(
                f"Question '{target}' not found in quiz '{quiz_id}'. "
                f"Quiz has {len(quiz_payload.questions)} questions."
            )

    # Deduplicate requested indices while preserving order
    resolved_indices = list(dict.fromkeys(resolved_indices))

    # Load document data
    doc, pdf_data = await _load_document_data(quiz_row.document_id, db)
    if not pdf_data or not pdf_data.get("is_valid"):
        raise InvalidDocumentContentError("Uploaded document data is unavailable or invalid.")

    # All existing question texts to avoid duplicate generation
    existing_stems = [q.question for q in quiz_payload.questions if q.question]

    # Prepare targets info
    targets_info = []
    for idx in resolved_indices:
        orig_q = quiz_payload.questions[idx]

        # Locate source passage
        passage_text = None
        source_p = orig_q.source_page
        source_s = orig_q.source_section

        if orig_q.source_passage_id:
            matched = next((p for p in pdf_data.get("passages", []) if p.get("id") == orig_q.source_passage_id), None)
            if matched:
                passage_text = matched.get("text")
                source_p = matched.get("page", source_p)
                source_s = matched.get("section", source_s)

        if not passage_text and orig_q.source_page is not None:
            matched = next((p for p in pdf_data.get("passages", []) if p.get("page") == orig_q.source_page), None)
            if matched:
                passage_text = matched.get("text")
                source_s = matched.get("section", source_s)

        if not passage_text:
            prio = prioritize_topic_passages(pdf_data, f"{orig_q.topic} {orig_q.question}", max_chars=3000)
            if prio.get("passages"):
                passage_text = prio["passages"][0].get("text")
                source_p = source_p if source_p is not None else prio["passages"][0].get("page", 1)
                source_s = source_s if source_s is not None else prio["passages"][0].get("section", "Document")

        if not passage_text:
            passage_text = pdf_data.get("preview", "")[:3000]

        if not passage_text or len(passage_text.strip()) < 40:
            raise ValueError(f"Insufficient source material in document to regenerate question {orig_q.question_id}.")

        # Difficulty override or inference from instruction
        target_diff = orig_q.difficulty or "Medium"
        if req.new_difficulty:
            target_diff = req.new_difficulty.capitalize()
        elif req.instruction:
            ins_low = req.instruction.lower()
            if any(w in ins_low for w in ["hard", "harder", "difficult", "advanced", "challenging"]):
                target_diff = "Hard"
            elif any(w in ins_low for w in ["easy", "easier", "simpler", "simple"]):
                target_diff = "Easy"

        # Question type override (respecting original expected slot type unless explicitly converted)
        target_type = getattr(orig_q, "expected_type", None) or orig_q.question_type or "MCQ"
        if req.new_question_type:
            target_type = req.new_question_type
        elif req.instruction:
            ins_low = req.instruction.lower()
            if any(w in ins_low for w in ["true/false", "true false", "t/f", "boolean", "true or false"]):
                target_type = "True/False"
            elif any(w in ins_low for w in ["short answer", "short response", "brief answer", "short question"]):
                target_type = "Short Answer"
            elif any(w in ins_low for w in ["mcq", "multiple choice", "multiple-choice"]):
                target_type = "MCQ"

        # Calibrate Bloom's level
        diff_low = target_diff.lower()
        bloom = "Remember" if diff_low == "easy" else ("Analyze" if diff_low == "hard" else "Understand")
        if req.instruction and "scenario" in req.instruction.lower():
            bloom = "Apply"

        ped_instr = req.instruction or "Generate a fresh high-quality question grounded in the source text."
        if req.instruction:
            ped_instr = f"User Refinement Instruction: {req.instruction}. Test concepts from the context."

        targets_info.append({
            "idx": idx,
            "orig_q": orig_q,
            "context": passage_text,
            "source_page": source_p,
            "source_section": source_s,
            "topic": orig_q.topic or "General",
            "qtype": target_type,
            "difficulty": target_diff,
            "bloom_level": bloom,
            "avoid_questions": [s for s in existing_stems if s != orig_q.question],
            "pedagogical_instructions": ped_instr,
        })

    # Provider selection
    provider = (req.provider or quiz_row.provider or "local").lower()
    replacements_audit: List[QuestionEditItem] = []

    if provider == "local":
        adapter_status = local_model_service.get_adapter_status()
        model, tokenizer = local_model_service.load_cached_peft_model(adapter_path=adapter_status["adapter_path"])

        async with _local_gpu_lock:
            # If multiple targets, generate in 1 parallel micro-batch!
            if len(targets_info) > 1:
                batch_specs = [
                    {
                        "context": t["context"],
                        "topic": t["topic"],
                        "qtype": t["qtype"],
                        "difficulty": t["difficulty"],
                        "bloom_level": t["bloom_level"],
                        "avoid_questions": t["avoid_questions"],
                        "pedagogical_instructions": t["pedagogical_instructions"],
                    }
                    for t in targets_info
                ]
                batch_results = await asyncio.to_thread(
                    local_model_service.generate_questions_local_parallel,
                    batch_specs,
                    model,
                    tokenizer,
                )
            else:
                batch_results = []
                t = targets_info[0]
                single_res, single_err = await asyncio.to_thread(
                    local_model_service.generate_single_question_local,
                    context=t["context"],
                    topic=t["topic"],
                    qtype=t["qtype"],
                    difficulty=t["difficulty"],
                    bloom_level=t["bloom_level"],
                    model=model,
                    tokenizer=tokenizer,
                    avoid_questions=t["avoid_questions"],
                    pedagogical_instructions=t["pedagogical_instructions"],
                )
                batch_results.append((single_res, single_err))

            # Validate each result and handle retries if needed
            for i, t_info in enumerate(targets_info):
                q_dict, err = batch_results[i] if i < len(batch_results) else (None, "No output")
                
                # If generation or initial parse failed, attempt retry
                if not q_dict or err:
                    q_dict, err = await asyncio.to_thread(
                        local_model_service.generate_single_question_local,
                        context=t_info["context"],
                        topic=t_info["topic"],
                        qtype=t_info["qtype"],
                        difficulty=t_info["difficulty"],
                        bloom_level=t_info["bloom_level"],
                        model=model,
                        tokenizer=tokenizer,
                        avoid_questions=t_info["avoid_questions"],
                        pedagogical_instructions=t_info["pedagogical_instructions"],
                        correction=f"Previous attempt produced: {err}. Output valid JSON.",
                    )

                if not q_dict:
                    raise RuntimeError(f"Failed to generate replacement for {t_info['orig_q'].question_id}: {err}")

                # Validate alignment & filters
                q_text = str(q_dict.get("question", "")).strip()
                ans_text = str(q_dict.get("correct_answer", "")).strip()
                opts_dict = q_dict.get("options")
                expl_text = str(q_dict.get("explanation", "")).strip()

                if UNSUPPORTED_AUTHOR_REGEX.search(q_text):
                    raise RuntimeError(f"Replacement contains unsupported author attribution: '{q_text}'")
                if IRRELEVANT_FILE_FORMAT_REGEX.search(q_text):
                    raise RuntimeError(f"Replacement contains irrelevant file format query: '{q_text}'")

                validate_question_answer_alignment(
                    question=q_text,
                    correct_answer=ans_text,
                    qtype=t_info["qtype"],
                    options=opts_dict if t_info["qtype"] == "MCQ" else None,
                    explanation=expl_text,
                    context=t_info["context"],
                )

                v_res = answer_verifier.verify_against_source(q_dict, t_info["context"])

                # Assemble replacement GeneratedQuestion
                rep_q = GeneratedQuestion(
                    question_id=t_info["orig_q"].question_id,
                    question=q_text,
                    question_type=t_info["qtype"],
                    options=opts_dict if t_info["qtype"] == "MCQ" else None,
                    correct_answer=ans_text,
                    explanation=expl_text or t_info["orig_q"].explanation,
                    topic=t_info["topic"],
                    difficulty=t_info["difficulty"],
                    source_page=t_info["source_page"],
                    source_section=t_info["source_section"],
                    source_passage_id=t_info["orig_q"].source_passage_id,
                    evidence=v_res.get("evidence"),
                    verification_status=v_res.get("status"),
                    verification_notes=v_res.get("reasons", []),
                    slot_index=getattr(t_info["orig_q"], "slot_index", None) or (t_info["idx"] + 1),
                    expected_type=t_info["qtype"],
                )

                # In-place replace in quiz_payload
                target_idx = t_info["idx"]
                quiz_payload.questions[target_idx] = rep_q

                replacements_audit.append(QuestionEditItem(
                    question_id=t_info["orig_q"].question_id,
                    original_question=t_info["orig_q"].question,
                    replacement_question=rep_q,
                ))

    elif provider == "groq":
        llm = LLMService(provider="groq")
        for t_info in targets_info:
            sys_prompt = (
                "You are an expert exam author. Generate a high-quality assessment question "
                "strictly grounded in the provided context text. Output raw JSON only matching the schema."
            )
            opt_schema = ',"options":{"A":"...","B":"...","C":"...","D":"..."}' if t_info["qtype"] == "MCQ" else ''
            user_prompt = (
                f"SOURCE CONTEXT:\n{t_info['context']}\n\n"
                f"INSTRUCTION: {t_info['pedagogical_instructions']}\n"
                f"Generate 1 {t_info['difficulty']} {t_info['qtype']} question.\n"
                f'JSON Schema: {{"question":"...",{opt_schema}"correct_answer":"...","explanation":"..."}}\n'
            )
            q_dict, err = await asyncio.to_thread(llm.generate_json, sys_prompt, user_prompt, max_tokens=350)
            if not q_dict:
                raise RuntimeError(f"Groq replacement failed: {err}")

            q_text = str(q_dict.get("question", "")).strip()
            ans_text = str(q_dict.get("correct_answer", "")).strip()
            opts_dict = q_dict.get("options")
            expl_text = str(q_dict.get("explanation", "")).strip()

            if UNSUPPORTED_AUTHOR_REGEX.search(q_text):
                raise RuntimeError(f"Replacement contains unsupported author attribution: '{q_text}'")
            if IRRELEVANT_FILE_FORMAT_REGEX.search(q_text):
                raise RuntimeError(f"Replacement contains irrelevant file format query: '{q_text}'")

            validate_question_answer_alignment(
                question=q_text,
                correct_answer=ans_text,
                qtype=t_info["qtype"],
                options=opts_dict if t_info["qtype"] == "MCQ" else None,
                explanation=expl_text,
                context=t_info["context"],
            )

            v_res = answer_verifier.verify_against_source(q_dict, t_info["context"])

            rep_q = GeneratedQuestion(
                question_id=t_info["orig_q"].question_id,
                question=q_text,
                question_type=t_info["qtype"],
                options=opts_dict if t_info["qtype"] == "MCQ" else None,
                correct_answer=ans_text,
                explanation=expl_text or t_info["orig_q"].explanation,
                topic=t_info["topic"],
                difficulty=t_info["difficulty"],
                source_page=t_info["source_page"],
                source_section=t_info["source_section"],
                source_passage_id=t_info["orig_q"].source_passage_id,
                evidence=v_res.get("evidence"),
                verification_status=v_res.get("status"),
                verification_notes=v_res.get("reasons", []),
                slot_index=getattr(t_info["orig_q"], "slot_index", None) or (t_info["idx"] + 1),
                expected_type=t_info["qtype"],
            )

            target_idx = t_info["idx"]
            quiz_payload.questions[target_idx] = rep_q

            replacements_audit.append(QuestionEditItem(
                question_id=t_info["orig_q"].question_id,
                original_question=t_info["orig_q"].question,
                replacement_question=rep_q,
            ))

    else:  # Demo / mock provider
        for t_info in targets_info:
            q_id = t_info["orig_q"].question_id
            target_t = t_info["qtype"]
            if target_t == "True/False":
                q_text = f"In {t_info['topic']}, the documented architecture provides atomic document-level operations and flexible document schemas."
                opts_dict = None
                ans_text = "True"
                expl_text = f"The documented architecture confirms atomic document-level operations and schema flexibility in {t_info['topic']}."
            elif target_t == "Short Answer":
                q_text = f"In the context of {t_info['topic']}, what core architectural capability is documented?"
                opts_dict = None
                ans_text = "Atomic document-level operations and flexible document schemas."
                expl_text = f"The documented architecture supports atomic document-level operations and schema flexibility in {t_info['topic']}."
            else:
                q_text = f"In the context of {t_info['topic']}, which statement accurately reflects the documented specification?"
                opts_dict = {
                    "A": "It provides atomic document-level operations and flexible document schemas.",
                    "B": "It enforces strict relational tables with immutable pre-allocated columns.",
                    "C": "It replaces all primary indexes with random hash partitions.",
                    "D": "It mandates synchronous block locking across all secondary replicas."
                }
                ans_text = "A"
                expl_text = "The documented architecture supports atomic document updates and schema flexibility."

            rep_q = GeneratedQuestion(
                question_id=q_id,
                question=q_text,
                question_type=target_t,
                options=opts_dict,
                correct_answer=ans_text,
                explanation=expl_text,
                topic=t_info["topic"],
                difficulty=t_info["difficulty"],
                source_page=t_info["source_page"] or 1,
                source_section=t_info["source_section"] or "Architecture",
                source_passage_id=t_info["orig_q"].source_passage_id,
                evidence="Documented specification confirms atomic document-level operations.",
                verification_status="verified",
                slot_index=getattr(t_info["orig_q"], "slot_index", None) or (t_info["idx"] + 1),
                expected_type=target_t,
            )
            target_idx = t_info["idx"]
            quiz_payload.questions[target_idx] = rep_q
            replacements_audit.append(QuestionEditItem(
                question_id=q_id,
                original_question=t_info["orig_q"].question,
                replacement_question=rep_q,
            ))

    # Synchronize slot_allocations and type_allocation
    updated_tallies: Dict[str, int] = {}
    for q in quiz_payload.questions:
        if q.question_type:
            updated_tallies[q.question_type] = updated_tallies.get(q.question_type, 0) + 1
    quiz_payload.type_allocation = updated_tallies

    if getattr(quiz_payload, "slot_allocations", None):
        for audit_item in replacements_audit:
            for s_info in quiz_payload.slot_allocations:
                if s_info.get("question_id") == audit_item.question_id:
                    s_info["expected_type"] = audit_item.replacement_question.question_type

    # Calculate duration
    duration = time.perf_counter() - t0
    if quiz_row.generation_duration_s:
        quiz_row.generation_duration_s = round(quiz_row.generation_duration_s + duration, 3)
    else:
        quiz_row.generation_duration_s = round(duration, 3)

    # Update quiz_row question_types if newly added
    cur_types = []
    if quiz_row.question_types:
        if isinstance(quiz_row.question_types, list):
            cur_types = list(quiz_row.question_types)
        elif isinstance(quiz_row.question_types, str):
            try:
                parsed_t = json.loads(quiz_row.question_types)
                if isinstance(parsed_t, list):
                    cur_types = parsed_t
                else:
                    cur_types = [str(parsed_t)]
            except Exception:
                cur_types = [t.strip() for t in quiz_row.question_types.split(",") if t.strip()]
    updated_types = list(dict.fromkeys(cur_types + [q.question_type for q in quiz_payload.questions if q.question_type]))
    quiz_row.question_types = json.dumps(updated_types)

    # Transactional save
    quiz_row.quiz_payload = quiz_payload.model_dump_json()
    await db.commit()
    await db.refresh(quiz_row)

    serialized_quiz = _serialize_quiz_response(quiz_row, quiz_payload)

    return QuestionEditResponse(
        quiz_id=quiz_id,
        edited_question_ids=[r.question_id for r in replacements_audit],
        edited_count=len(replacements_audit),
        unchanged_count=len(quiz_payload.questions) - len(replacements_audit),
        total_count=len(quiz_payload.questions),
        replacements=replacements_audit,
        quiz=serialized_quiz,
    )


async def get_quiz_export_data(
    quiz_id: str,
    db: AsyncSession,
) -> Optional[Tuple[GeneratedQuiz, str, Optional[Dict[str, Any]]]]:
    """
    Retrieves the deserialized GeneratedQuiz, associated document filename, and latest
    evaluation payload (if completed) for export generation.
    """
    stmt = (
        select(Quiz, Document.filename)
        .outerjoin(Document, Quiz.document_id == Document.id)
        .where(Quiz.id == quiz_id)
    )
    result = (await db.execute(stmt)).first()
    if not result:
        return None

    quiz_row, doc_filename = result

    try:
        raw_dict = json.loads(quiz_row.quiz_payload)
        quiz_payload = GeneratedQuiz(**raw_dict)
    except Exception:
        quiz_payload = GeneratedQuiz(
            title=quiz_row.title or "GenQuiz Assessment",
            topic=quiz_row.topic or "General",
            difficulty=quiz_row.difficulty or "Medium",
            questions=[],
            source_grounding="Stored quiz payload",
        )

    # Fetch latest evaluation payload if available
    latest_eval: Optional[Dict[str, Any]] = None
    attempt_stmt = (
        select(Attempt)
        .where(Attempt.quiz_id == quiz_id)
        .order_by(Attempt.submitted_at.desc())
        .limit(1)
    )
    attempt_row = (await db.execute(attempt_stmt)).scalars().first()
    if attempt_row and attempt_row.evaluation_payload:
        try:
            latest_eval = json.loads(attempt_row.evaluation_payload)
        except Exception:
            latest_eval = None

    return quiz_payload, doc_filename or "document.pdf", latest_eval
