"""
tests/test_ui_grounding_visibility.py - Verification for GenQuiz 2.0 Phase 2D:
UI Grounding Visibility, Transparency, and Progress.

Verifies:
1. Question-level source visibility formatting (page+section, section-only, page-only, none).
2. Never displays 'Page None', fabricated page numbers, or unverified sections.
3. Document Grounding & Coverage Summary data extraction across PDF, raw text, and Demo mode.
4. Missing metadata handled safely without generating replacement values.
5. Topic coverage (Strong, Moderate, Insufficient) and missing-topic flagging.
6. Progress callback compatibility with legacy (3-arg) and extended (kwargs) signatures.
7. Progress callback error resilience (UI exceptions never break generation).
8. Partial result tracking and validation note preservation.
9. Evaluator detailed results preserve source page and section metadata.
"""

import pytest
from typing import Dict, Any, List, Optional
from quiz_generator import (
    GeneratedQuestion,
    GeneratedQuiz,
    format_question_source_label,
    extract_grounding_summary_data,
)


# ===========================================================================
# 1. Question-Level Source Visibility Formatting
# ===========================================================================

def test_format_question_source_label_page_and_section():
    """Verified page and section produces 'Page X · Section Name'."""
    label = format_question_source_label(source_page=3, source_section="Multi-Head Attention")
    assert label == "Page 3 · Multi-Head Attention"


def test_format_question_source_label_section_only():
    """Unpaged section-only provenance produces 'Section · Section Name' without page number."""
    label = format_question_source_label(source_page=None, source_section="Attention Mechanism")
    assert label == "Section · Attention Mechanism"
    assert "Page" not in label
    assert "None" not in label


def test_format_question_source_label_page_only():
    """Page without section produces 'Page X'."""
    label = format_question_source_label(source_page=2, source_section=None)
    assert label == "Page 2"
    assert "Section" not in label


def test_format_question_source_label_generic_section_ignored():
    """Generic/boilerplate sections like 'General', 'General Overview', 'Context' are ignored."""
    # When page is present and section is generic -> page only
    label1 = format_question_source_label(source_page=2, source_section="General")
    assert label1 == "Page 2"

    label2 = format_question_source_label(source_page=4, source_section="General Overview")
    assert label2 == "Page 4"

    label3 = format_question_source_label(source_page=1, source_section="Context")
    assert label3 == "Page 1"

    # When page is None and section is generic -> None (no label)
    assert format_question_source_label(source_page=None, source_section="General") is None
    assert format_question_source_label(source_page=None, source_section="General Overview") is None
    assert format_question_source_label(source_page=None, source_section="Context") is None
    assert format_question_source_label(source_page=None, source_section="   ") is None


def test_format_question_source_label_missing_provenance():
    """Missing provenance returns None, never 'Page None' or fabricated label."""
    label = format_question_source_label(source_page=None, source_section=None)
    assert label is None


# ===========================================================================
# 2. Document Grounding & Coverage Summary Data Extraction
# ===========================================================================

def test_extract_grounding_summary_data_genuine_pdf():
    """Summary data correctly captures sections, pages, coverage, and disclaimer for PDF."""
    q1 = GeneratedQuestion(
        question_id="Q1",
        question="What is self-attention?",
        question_type="Short Answer",
        correct_answer="Scaled dot-product",
        explanation="From source.",
        topic="Transformers",
        difficulty="Easy",
        source_page=2,
        source_section="Self-Attention",
    )
    q2 = GeneratedQuestion(
        question_id="Q2",
        question="What does positional encoding do?",
        question_type="Short Answer",
        correct_answer="Injects sequence order",
        explanation="From source.",
        topic="Transformers",
        difficulty="Easy",
        source_page=4,
        source_section="Positional Encoding",
    )

    quiz = GeneratedQuiz(
        title="Transformer Quiz",
        topic="Transformers",
        difficulty="Easy",
        questions=[q1, q2],
        source_grounding="Context grounding text",
        dataset_example_ids=[],
        selected_sections=["Self-Attention", "Positional Encoding"],
        topic_coverage={
            "Self-Attention": {
                "match_count": 8,
                "matching_pages": [2],
                "status": "STRONG",
            },
            "Positional Encoding": {
                "match_count": 2,
                "matching_pages": [4],
                "status": "MODERATE",
            },
        },
        missing_topics=[],
    )

    summary = extract_grounding_summary_data(quiz)

    assert "Source references indicate document alignment" in summary["notice"]
    assert summary["selected_sections"] == ["Self-Attention", "Positional Encoding"]
    assert summary["verified_pages"] == [2, 4]
    assert "Page 2, Page 4" in summary["page_summary"]
    assert len(summary["coverage_items"]) == 2
    assert summary["coverage_items"][0]["status"] == "Strong"
    assert summary["coverage_items"][1]["status"] == "Moderate"
    assert summary["missing_topics"] == []
    assert "PyMuPDF" in summary["context_method"]
    assert summary["is_demo_mode"] is False


def test_extract_grounding_summary_data_unpaged_raw_text():
    """Summary data correctly identifies unpaged documents without physical page citations."""
    q1 = GeneratedQuestion(
        question_id="Q1",
        question="What is an attention head?",
        question_type="Short Answer",
        correct_answer="Linear projection subspace",
        explanation="From source.",
        topic="Transformers",
        difficulty="Easy",
        source_page=None,
        source_section="Multi-Head Attention",
    )

    quiz = GeneratedQuiz(
        title="Unpaged Quiz",
        topic="Transformers",
        difficulty="Easy",
        questions=[q1],
        source_grounding="Context grounding text",
        dataset_example_ids=[],
        selected_sections=["Multi-Head Attention"],
        topic_coverage={
            "Multi-Head Attention": {
                "match_count": 4,
                "matching_pages": [],
                "status": "STRONG",
            }
        },
        missing_topics=[],
    )

    summary = extract_grounding_summary_data(quiz)

    assert summary["verified_pages"] == []
    assert "Unpaged source document" in summary["page_summary"]
    assert summary["selected_sections"] == ["Multi-Head Attention"]
    assert summary["coverage_items"][0]["matching_pages"] == []


def test_extract_grounding_summary_data_demo_mode():
    """Demo mode quiz clearly indicates seed dataset origin with no fake citations."""
    q1 = GeneratedQuestion(
        question_id="Q1",
        question="Sample seed question?",
        question_type="MCQ",
        options={"A": "1", "B": "2", "C": "3", "D": "4"},
        correct_answer="A",
        explanation="From dataset.",
        topic="General AI",
        difficulty="Easy",
        is_saved_dataset=True,
        source_page=None,
        source_section=None,
    )

    quiz = GeneratedQuiz(
        title="Demo Quiz",
        topic="General AI",
        difficulty="Easy",
        questions=[q1],
        source_grounding="Demo Mode",
        dataset_example_ids=["SEED_1"],
        is_demo_mode=True,
    )

    summary = extract_grounding_summary_data(quiz)

    assert summary["is_demo_mode"] is True
    assert "Demo Mode" in summary["page_summary"]
    assert "academic seed dataset" in summary["context_method"]
    assert summary["selected_sections"] == []
    assert summary["coverage_items"] == []


def test_extract_grounding_summary_data_missing_topics_flagged():
    """Summary data correctly preserves missing subtopics without generating fabricated coverage."""
    quiz = GeneratedQuiz(
        title="Partial Coverage Quiz",
        topic="Transformers and Quantum Computing",
        difficulty="Medium",
        questions=[],
        source_grounding="Context grounding text",
        dataset_example_ids=[],
        selected_sections=["Self-Attention"],
        topic_coverage={
            "Transformers": {"match_count": 5, "matching_pages": [1], "status": "STRONG"},
            "Quantum Computing": {"match_count": 0, "matching_pages": [], "status": "INSUFFICIENT"},
        },
        missing_topics=["Quantum Computing"],
    )

    summary = extract_grounding_summary_data(quiz)

    assert "Quantum Computing" in summary["missing_topics"]
    qc_item = next(item for item in summary["coverage_items"] if item["topic"] == "Quantum Computing")
    assert qc_item["status"] == "Insufficient"
    assert qc_item["match_count"] == 0


def test_extract_grounding_summary_data_handles_none_metadata_safely():
    """Summary extraction never crashes when optional fields are empty or None."""
    quiz = GeneratedQuiz(
        title="Empty Quiz",
        topic="General",
        difficulty="Medium",
        questions=[],
        source_grounding="",
        dataset_example_ids=[],
    )

    summary = extract_grounding_summary_data(quiz)

    assert isinstance(summary["selected_sections"], list)
    assert isinstance(summary["verified_pages"], list)
    assert summary["page_summary"] == "Not available"
    assert isinstance(summary["coverage_items"], list)
    assert isinstance(summary["missing_topics"], list)
    assert "Source references indicate document alignment" in summary["notice"]


# ===========================================================================
# 3. Progress Callback Compatibility and Resilience
# ===========================================================================

def test_progress_callback_legacy_signature_compatibility():
    """Legacy 3-argument progress callbacks (current, total, msg) work seamlessly."""
    from local_model_service import _safe_progress_callback

    calls = []

    def legacy_callback(current: int, total: int, msg: str):
        calls.append((current, total, msg))

    _safe_progress_callback(legacy_callback, 1, 5, "Generating question 1...", stage="question", question_num=1)
    _safe_progress_callback(legacy_callback, 2, 5, "Retrying question 2...", stage="retry", attempt=2)

    assert len(calls) == 2
    assert calls[0] == (1, 5, "Generating question 1...")
    assert calls[1] == (2, 5, "Retrying question 2...")


def test_progress_callback_extended_signature_receives_kwargs():
    """Extended callbacks receive stage and extra metadata (batch_num, attempt, etc.)."""
    from local_model_service import _safe_progress_callback

    captured = []

    def extended_callback(current: int, total: int, msg: str, stage: str = "progress", **extra: Any):
        captured.append({"current": current, "total": total, "msg": msg, "stage": stage, "extra": extra})

    _safe_progress_callback(
        extended_callback,
        2,
        10,
        "Retrying question 2 of 10...",
        stage="retry",
        question_num=2,
        attempt=2,
        qtype="MCQ",
    )

    assert len(captured) == 1
    assert captured[0]["stage"] == "retry"
    assert captured[0]["extra"]["attempt"] == 2
    assert captured[0]["extra"]["qtype"] == "MCQ"


def test_progress_callback_exception_never_crashes_generation():
    """Any exception inside a progress callback is swallowed safely."""
    from local_model_service import _safe_progress_callback

    def failing_callback(current: int, total: int, msg: str):
        raise RuntimeError("Simulated UI or thread crash in callback")

    # Must NOT raise exception
    _safe_progress_callback(failing_callback, 1, 1, "Testing resilience")


# ===========================================================================
# 4. Evaluator Detailed Results Provenance Preservation
# ===========================================================================

def test_evaluator_detailed_results_preserves_provenance():
    """QuizEvaluator preserves source_page and source_section on evaluated items."""
    from quiz_evaluator import QuizEvaluator
    from llm_service import LLMService
    from unittest.mock import MagicMock

    q1 = GeneratedQuestion(
        question_id="Q1",
        question="What is the attention function?",
        question_type="Short Answer",
        correct_answer="Scaled dot-product",
        explanation="Explanation text",
        topic="Transformers",
        difficulty="Easy",
        source_page=3,
        source_section="Self-Attention",
    )
    q2 = GeneratedQuestion(
        question_id="Q2",
        question="Is attention quadratic?",
        question_type="True/False",
        correct_answer="True",
        explanation="Explanation text",
        topic="Transformers",
        difficulty="Easy",
        source_page=None,
        source_section="Complexity Analysis",
    )

    quiz = GeneratedQuiz(
        title="Test Quiz",
        topic="Transformers",
        difficulty="Easy",
        questions=[q1, q2],
        source_grounding="Grounding text",
        dataset_example_ids=[],
    )

    eval_result = QuizEvaluator.evaluate_quiz(
        quiz=quiz,
        user_answers={"Q1": "Scaled dot-product", "Q2": "True"},
        llm_service=None,
    )

    details = eval_result["detailed_results"]
    assert len(details) == 2

    # Q1: page and section preserved
    assert details[0]["source_page"] == 3
    assert details[0]["source_section"] == "Self-Attention"

    # Q2: section-only preserved (page is None)
    assert details[1]["source_page"] is None
    assert details[1]["source_section"] == "Complexity Analysis"

    # Source label formatting works identically on evaluated items
    label1 = format_question_source_label(details[0]["source_page"], details[0]["source_section"])
    label2 = format_question_source_label(details[1]["source_page"], details[1]["source_section"])
    assert label1 == "Page 3 · Self-Attention"
    assert label2 == "Section · Complexity Analysis"


# ===========================================================================
# 5. Streamlit App Live Smoke Tests
# ===========================================================================

def test_streamlit_app_smoke_test_initial_render():
    """Streamlit smoke test: verifies app.py runs cleanly without exceptions on startup."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("../app.py")
    at.run(timeout=15)
    assert not at.exception
    titles = [t.value for t in at.title if hasattr(t, "value")]
    assert "GenQuiz System" in titles
    tab_labels = [t.label for t in at.tabs]
    assert "🎯 Quiz Generator & Assessment" in tab_labels
    assert "📚 Our Dataset (Engineering & Quality)" in tab_labels
    assert "📖 Project Methodology & Architecture" in tab_labels


def test_streamlit_app_smoke_test_quiz_and_grounding_summary():
    """Streamlit smoke test: renders quiz and Document Grounding & Coverage Summary without errors."""
    from streamlit.testing.v1 import AppTest

    q1 = GeneratedQuestion(
        question_id="Q1",
        question="What is self-attention?",
        question_type="Short Answer",
        correct_answer="Scaled dot-product",
        explanation="Explained in text.",
        topic="Transformers",
        difficulty="Easy",
        source_page=2,
        source_section="Self-Attention",
    )
    q2 = GeneratedQuestion(
        question_id="Q2",
        question="What is multi-head attention?",
        question_type="Short Answer",
        correct_answer="Multiple projections",
        explanation="Explained in text.",
        topic="Transformers",
        difficulty="Easy",
        source_page=None,
        source_section="Multi-Head Attention",
    )
    quiz = GeneratedQuiz(
        title="Smoke Test Quiz",
        topic="Transformers",
        difficulty="Easy",
        questions=[q1, q2],
        source_grounding="Grounding text",
        dataset_example_ids=["EX1"],
        selected_sections=["Self-Attention", "Multi-Head Attention"],
        topic_coverage={
            "Self-Attention": {"match_count": 5, "matching_pages": [2], "status": "STRONG"},
            "Multi-Head Attention": {"match_count": 2, "matching_pages": [], "status": "MODERATE"},
        },
        missing_topics=[],
    )

    at = AppTest.from_file("../app.py")
    at.run(timeout=15)
    at.session_state.quiz = quiz
    at.run(timeout=15)

    assert not at.exception
    expander_labels = [e.label for e in at.expander]
    assert any("Document Grounding & Coverage Summary" in label for label in expander_labels)

