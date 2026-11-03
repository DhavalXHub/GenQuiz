"""
tests/test_diagnostic.py - Diagnostic assessment and topic-wise knowledge analysis.

Covers: topic extraction (headings, page fallback, invalid docs), question-to-topic mapping
(section, evidence, page, content, unmapped), diagnostic creation, submission and scoring,
missing metadata, empty results, repeated attempts, document switching, and a headless
render of the Streamlit tab.
"""

import os
from unittest.mock import MagicMock

import pytest

import diagnostic as dg
from pdf_processor import extract_text_from_pdf
from quiz_evaluator import QuizEvaluator
from quiz_generator import GeneratedQuestion, GeneratedQuiz, parse_user_prompt

SAMPLE = "sample_documents/attention_and_transformers.pdf"
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")


@pytest.fixture(scope="module")
def pdf():
    return extract_text_from_pdf(SAMPLE)


@pytest.fixture(scope="module")
def topics(pdf):
    return dg.extract_document_topics(pdf)


def _topic(topics, name):
    return next(t for t in topics if t["name"] == name)


def _q(qid, section=None, page=None, key="A", question=None, evidence=None, qtype="MCQ", options=None):
    return GeneratedQuestion(
        question_id=qid,
        question=question or f"Question {qid} about the document content for testing?",
        question_type=qtype,
        options=(options or {"A": "Alpha option", "B": "Beta option", "C": "Gamma option", "D": "Delta option"})
        if qtype == "MCQ" else None,
        correct_answer=key,
        explanation="Explanation text.",
        topic="Transformers",
        difficulty="Medium",
        source_page=page,
        source_section=section,
        evidence=evidence,
    )


def _quiz(questions):
    return GeneratedQuiz(title="Diagnostic", topic="General PDF Content", difficulty="Medium",
                         questions=questions, source_grounding="PDF")


# ===========================================================================
# Topic identification
# ===========================================================================

def test_topics_come_from_document_headings(topics):
    assert [t["name"] for t in topics] == [
        "Introduction to the Transformer", "Self-Attention and Scaled Dot-Product Attention",
        "Multi-Head Attention", "Positional Encoding", "Feed-Forward Networks and Residual Connections",
    ]
    assert all(t["basis"] == "heading" for t in topics)
    assert _topic(topics, "Positional Encoding")["pages"] == [2]


def test_page_topics_when_no_headings():
    doc = {"is_valid": True, "has_page_numbers": True, "page_texts": [
        {"page": 1, "text": "plain text without any heading lines at all. " * 6},
        {"page": 2, "text": "more plain sentences continue here for the second page. " * 6},
    ]}
    t = dg.extract_document_topics(doc)
    assert [x["name"] for x in t] == ["Page 1", "Page 2"] and all(x["basis"] == "page" for x in t)


@pytest.mark.parametrize("doc", [None, {}, {"is_valid": False}, {"is_valid": True, "page_texts": []}])
def test_no_topics_for_missing_or_invalid_document(doc):
    assert dg.extract_document_topics(doc) == []


# ===========================================================================
# Topic mapping
# ===========================================================================

def test_mapping_by_section_metadata(topics):
    tid, basis = dg.map_question_to_topic(_q("Q1", section="4. Positional Encoding", page=2), topics)
    assert tid == _topic(topics, "Positional Encoding")["topic_id"] and basis == "section metadata"


def test_mapping_by_evidence_quote(topics):
    ev = "Multi-Head Attention linearly projects queries, keys, and values h times into lower-dimensional spaces."
    tid, basis = dg.map_question_to_topic(_q("Q1", evidence=ev), topics)
    assert tid == _topic(topics, "Multi-Head Attention")["topic_id"] and basis == "evidence quote"


def test_page_metadata_ignored_when_page_has_several_topics(topics):
    # Page 2 holds three topics: page alone is not enough; falls through to content match
    q = _q("Q1", page=2, question="What are added to the input embeddings to give order information?",
           options={"A": "positional encodings using sinusoidal functions", "B": "x1", "C": "x2", "D": "x3"})
    tid, basis = dg.map_question_to_topic(q, topics)
    assert basis == "content match" and tid == _topic(topics, "Positional Encoding")["topic_id"]


def test_mapping_by_single_topic_page():
    doc_topics = [{"topic_id": "T1", "name": "Page 1", "heading": None, "pages": [1], "text": "abc", "basis": "page"},
                  {"topic_id": "T2", "name": "Page 2", "heading": None, "pages": [2], "text": "def", "basis": "page"}]
    assert dg.map_question_to_topic(_q("Q1", page=2), doc_topics) == ("T2", "page metadata")


def test_missing_metadata_and_unrelated_content_is_unmapped(topics):
    q = _q("Q1", question="Which planet in the solar system has the most moons?",
           options={"A": "Saturn", "B": "Mars", "C": "Venus", "D": "Mercury"})
    assert dg.map_question_to_topic(q, topics) == (None, "unmapped")
    assert dg.map_question_to_topic(q, []) == (None, "unmapped")


# ===========================================================================
# Diagnostic creation
# ===========================================================================

@pytest.mark.parametrize("n,types,expected", [
    (10, ["MCQ", "True/False"], {"MCQ": 5, "True/False": 5}),
    (7, ["MCQ", "True/False", "Short Answer"], {"MCQ": 3, "True/False": 2, "Short Answer": 2}),
    (4, ["MCQ"], {"MCQ": 4}),
])
def test_diagnostic_prompt_covers_whole_document(n, types, expected):
    parsed = parse_user_prompt(dg.build_diagnostic_prompt(n, "Hard", types))
    assert parsed["count"] == n and parsed["type_counts"] == expected
    assert parsed["topic"] == "General PDF Content" and parsed["difficulty"] == "Hard"


def test_run_diagnostic_uses_existing_generator(pdf):
    gen = MagicMock()
    dg.run_diagnostic(gen, pdf, 6, "Easy", ["MCQ"], force_demo=True)
    kwargs = gen.generate_quiz.call_args.kwargs
    assert kwargs["pdf_text_or_dict"] is pdf and kwargs["force_demo"] is True
    assert "Generate 6 questions" in kwargs["user_prompt"]


# ===========================================================================
# Submission, scoring and analysis
# ===========================================================================

def _scored(topics):
    qs = [
        _q("Q1", section="4. Positional Encoding", page=2, key="A"),
        _q("Q2", section="4. Positional Encoding", page=2, key="B"),
        _q("Q3", section="3. Multi-Head Attention", page=2, key="C"),
        _q("Q4", section="3. Multi-Head Attention", page=2, key="D"),
        _q("Q5", section="1. Introduction to the Transformer", page=1, key="A"),
        _q("Q6", question="Which planet in the solar system has the most moons?", key="A",
           options={"A": "Saturn", "B": "Mars", "C": "Venus", "D": "Mercury"}),
    ]
    answers = {"Q1": "B", "Q2": "A", "Q3": "C", "Q4": "D", "Q5": "A", "Q6": "A"}
    quiz = _quiz(qs)
    evaluation = QuizEvaluator.evaluate_quiz(quiz, answers, llm_service=None)
    return quiz, evaluation, dg.analyze_diagnostic(quiz, evaluation, topics)


def test_scoring_and_topic_accuracy(topics):
    _, evaluation, a = _scored(topics)
    assert a["overall"]["total_questions"] == 6 and a["overall"]["correct"] == 4
    assert a["overall"]["percentage"] == pytest.approx(evaluation["percentage"])
    rows = {r["topic"]: r for r in a["topics"]}
    assert rows["Positional Encoding"]["accuracy"] == 0.0 and rows["Positional Encoding"]["status"] == "Weak"
    assert rows["Multi-Head Attention"]["accuracy"] == 100.0 and rows["Multi-Head Attention"]["status"] == "Strong"
    assert rows["Introduction to the Transformer"]["status"] == "Strong (tentative)"


def test_strong_weak_unmapped_and_not_assessed(topics):
    _, _, a = _scored(topics)
    assert a["weak_topics"] == ["Positional Encoding"]
    assert set(a["strong_topics"]) == {"Multi-Head Attention", "Introduction to the Transformer"}
    assert a["unmapped_questions"] == 1
    assert set(a["not_assessed_topics"]) == {"Self-Attention and Scaled Dot-Product Attention",
                                            "Feed-Forward Networks and Residual Connections"}
    assert "Unmapped" not in [r["topic"] for r in a["topics"]]


def test_incorrect_questions_revision_and_recommendation(topics):
    _, _, a = _scored(topics)
    assert [r["question_id"] for r in a["incorrect_questions"]] == ["Q1", "Q2"]
    assert all(c["topic"] == "Positional Encoding" and c["concept"] for c in a["revision_concepts"])
    assert a["revision_concepts"][0]["source"] == "Page 2 · 4. Positional Encoding"
    rec = a["recommendation"]
    assert rec["action"] == "revise" and rec["topics"] == ["Positional Encoding"] and "page" in rec["message"]


def test_all_unmapped_questions_give_no_topic_scores(topics):
    q = _q("Q1", question="Which planet in the solar system has the most moons?",
           options={"A": "Saturn", "B": "Mars", "C": "Venus", "D": "Mercury"})
    quiz = _quiz([q])
    a = dg.analyze_diagnostic(quiz, QuizEvaluator.evaluate_quiz(quiz, {"Q1": "A"}), topics)
    assert a["topics"] == [] and a["unmapped_questions"] == 1
    assert a["recommendation"]["action"] == "assess"  # nothing measured weak; remaining topics untested
    a2 = dg.analyze_diagnostic(quiz, QuizEvaluator.evaluate_quiz(quiz, {"Q1": "A"}), [])
    assert a2["recommendation"]["action"] == "retake"


def test_empty_results():
    a = dg.analyze_diagnostic(_quiz([]), {"detailed_results": []}, [])
    assert a["overall"] == {"total_questions": 0, "correct": 0, "earned_points": 0, "percentage": 0.0}
    assert a["topics"] == [] and a["recommendation"]["action"] == "none"
    assert dg.analyze_diagnostic(_quiz([]), None, [])["overall"]["total_questions"] == 0


def test_unanswered_questions_score_zero(topics):
    quiz = _quiz([_q("Q1", section="4. Positional Encoding", key="A")])
    a = dg.analyze_diagnostic(quiz, QuizEvaluator.evaluate_quiz(quiz, {"Q1": ""}), topics)
    assert a["overall"]["correct"] == 0 and a["reviews"][0]["user_answer"] == "(Not answered)"


# ===========================================================================
# Session store: repeated attempts and document switching
# ===========================================================================

def test_repeated_attempts_and_document_isolation(topics):
    store = {}
    quiz, evaluation, _ = _scored(topics)
    a_entry = dg.get_document_store(store, "docA", "a.pdf")
    for _ in range(2):
        a_entry["active"] = dg.new_attempt(quiz, topics, {"n": 6, "difficulty": "Medium"})
        dg.complete_attempt(a_entry, a_entry["active"], {"Q1": "A"}, evaluation)
    b_entry = dg.get_document_store(store, "docB", "b.pdf")
    b_entry["active"] = dg.new_attempt(_quiz([]), [], {"n": 3, "difficulty": "Easy"})

    assert len(store["docA"]["attempts"]) == 2 and store["docA"]["active"] is None
    assert store["docA"]["attempts"][0]["attempt_id"] != store["docA"]["attempts"][1]["attempt_id"]
    assert store["docB"]["attempts"] == [] and store["docB"]["active"] is not None
    assert dg.get_document_store(store, "docA") is a_entry  # switching back keeps history


def test_fingerprint_separates_documents_with_same_name_and_preview(pdf):
    other = dict(pdf, text=pdf["text"] + " extra appendix text")
    assert dg.document_fingerprint(pdf, "x.pdf") != dg.document_fingerprint(other, "x.pdf")
    assert dg.document_fingerprint(pdf, "x.pdf") == dg.document_fingerprint(dict(pdf), "x.pdf")
    assert dg.document_fingerprint({"is_valid": False}, "x.pdf") is None


# ===========================================================================
# Streamlit tab (headless)
# ===========================================================================

def _app_with_doc(pdf):
    from streamlit.testing.v1 import AppTest
    from conversational_agent import get_initial_conversation_state
    at = AppTest.from_file(APP, default_timeout=120)
    conv = get_initial_conversation_state()
    conv["current_doc_name"] = "attention.pdf"
    at.session_state["extracted_pdf_data"] = pdf
    at.session_state["conversation_state"] = conv
    return at


def test_tab_renders_without_document():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("Upload a PDF" in i.value for i in at.info)


def test_tab_renders_active_attempt_and_dashboard(pdf, topics):
    quiz, evaluation, _ = _scored(topics)
    fp = dg.document_fingerprint(pdf, "attention.pdf")
    entry = {"doc_name": "attention.pdf", "attempts": [], "active": None}
    done = dg.new_attempt(quiz, topics, {"n": 6, "difficulty": "Medium", "types": ["MCQ"]})
    dg.complete_attempt(entry, done, {}, evaluation)
    entry["active"] = dg.new_attempt(quiz, topics, {"n": 6, "difficulty": "Medium", "types": ["MCQ"]})

    at = _app_with_doc(pdf)
    at.session_state["diagnostic_store"] = {fp: entry}
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert {"Diagnostic score", "Correct answers", "Topics assessed"} <= set(labels)
    assert any(b.label.startswith("✅ Submit Diagnostic") for b in at.button)
    assert any("Recommended next step" in i.value for i in at.info)

    charts = []

    def walk(node):
        if getattr(node, "type", None) == "vega_lite_chart" and '"color"' in str(node.proto.spec):
            charts.append(node)
        for child in getattr(node, "children", {}).values():
            walk(child)

    walk(at._tree)
    assert charts, "topic-wise performance chart should render"
