"""
tests/test_integration_polish.py - Final-integration fixes.

Verifies:
1. Friendly generation-error wording for known failure classes (with a generic fallback).
2. Short-answer grading never routes to the local quiz-writing model (rule-based fallback is used
   and labelled), while cloud graders are still used.
3. The AI answer-key notice is shown on diagnostic/adaptive result pages.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from llm_service import LLMService
from quiz_evaluator import SemanticShortAnswerEvaluator
from ui_messages import ANSWER_KEY_NOTICE, describe_generation_error

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")


@pytest.mark.parametrize("message,expected", [
    ("LORA_ADAPTER_NOT_FOUND: missing", "adapter was not found"),
    ("NO_API_KEY: Live LLM generation requires a valid API key", "API key"),
    ("API Rate limit reached (groq).", "rate limit"),
    ("LOCAL_CUDA_OOM: GPU memory was exhausted", "out of memory"),
    ("Local model returned only 1 of 5 requested questions (below threshold of 3 required)", "passed validation"),
    ("something unexpected", "did not complete"),
])
def test_generation_errors_are_explained(message, expected):
    headline, hint = describe_generation_error(RuntimeError(message))
    assert expected.lower() in (headline + " " + hint).lower()


def _sa_item():
    return [{"question_id": "Q1", "question": "What do positional encodings add?",
             "correct_answer": "order information", "explanation": "e", "user_answer": "token order information"}]


def test_short_answer_grading_skips_local_quiz_model():
    llm = LLMService(provider="local")
    with patch.object(LLMService, "has_active_credentials", return_value=True), \
         patch.object(LLMService, "generate_json") as gen:
        res = SemanticShortAnswerEvaluator.evaluate_batch(_sa_item(), llm_service=llm)
    gen.assert_not_called()
    assert res["Q1"]["evaluator_type"] == "rule_based_fallback"


def test_short_answer_grading_still_uses_cloud_grader():
    llm = LLMService(api_key="fake-key", provider="groq")
    verdict = {"evaluations": [{"question_id": "Q1", "score": 1.0, "status": "Correct", "feedback": "ok",
                                "key_concepts_identified": [], "key_concepts_missed": []}]}
    with patch.object(LLMService, "generate_json", return_value=(verdict, None)) as gen:
        res = SemanticShortAnswerEvaluator.evaluate_batch(_sa_item(), llm_service=llm)
    gen.assert_called_once()
    assert res["Q1"]["evaluator_type"] == "llm"


def test_answer_key_notice_shown_on_results_page():
    import diagnostic as dg
    from conversational_agent import get_initial_conversation_state
    from pdf_processor import extract_text_from_pdf
    from quiz_evaluator import QuizEvaluator
    from quiz_generator import GeneratedQuestion, GeneratedQuiz
    from streamlit.testing.v1 import AppTest

    pdf = extract_text_from_pdf("sample_documents/attention_and_transformers.pdf")
    topics = dg.extract_document_topics(pdf)
    q = GeneratedQuestion(question_id="Q1", question="What do positional encodings provide?", question_type="MCQ",
                          options={"A": "order information", "B": "b", "C": "c", "D": "d"}, correct_answer="A",
                          explanation="x", topic="t", difficulty="Medium", source_section="4. Positional Encoding")
    quiz = GeneratedQuiz(title="t", topic="t", difficulty="Medium", questions=[q], source_grounding="PDF")
    entry = dg.get_document_store({}, "x", "a.pdf")
    dg.complete_attempt(entry, dg.new_attempt(quiz, topics, {"n": 1, "difficulty": "Medium"}), {"Q1": "A"},
                        QuizEvaluator.evaluate_quiz(quiz, {"Q1": "A"}))
    at = AppTest.from_file(APP, default_timeout=120)
    conv = get_initial_conversation_state(); conv["current_doc_name"] = "a.pdf"
    at.session_state["extracted_pdf_data"] = pdf
    at.session_state["conversation_state"] = conv
    at.session_state["diagnostic_store"] = {dg.document_fingerprint(pdf, "a.pdf"): entry}
    at.run()
    assert not at.exception
    assert any(c.value == ANSWER_KEY_NOTICE for c in at.caption)
    assert any("Workflow:" in c.value for c in at.caption)
