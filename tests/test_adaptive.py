"""
tests/test_adaptive.py - Adaptive learning on top of the Diagnostic Assessment.

Covers: weak-topic selection, adaptive generation and topic targeting, difficulty adaptation,
duplicate-question avoidance (generator hook + final filter), missing topic metadata, empty
diagnostic results, multiple attempts, improvement calculations, switching PDFs,
session-state handling and Streamlit rendering.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

import adaptive as ad
import diagnostic as dg
from pdf_processor import extract_text_from_pdf
from quiz_evaluator import QuizEvaluator
from quiz_generator import GeneratedQuestion, GeneratedQuiz

SAMPLE = "sample_documents/attention_and_transformers.pdf"
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")
PE, MHA, INTRO = "4. Positional Encoding", "3. Multi-Head Attention", "1. Introduction to the Transformer"


@pytest.fixture(scope="module")
def pdf():
    return extract_text_from_pdf(SAMPLE)


@pytest.fixture(scope="module")
def topics(pdf):
    return dg.extract_document_topics(pdf)


def _quiz(spec, prefix="Q"):
    """spec: list of (section, correct_bool) -> (quiz, answers) with section metadata."""
    qs, answers = [], {}
    for i, (section, correct) in enumerate(spec, 1):
        qid = f"{prefix}{i}"
        qs.append(GeneratedQuestion(
            question_id=qid, question=f"{prefix} question {i} on {section or 'nothing'} for practice?",
            question_type="MCQ", options={"A": "first alt", "B": "second alt", "C": "third alt", "D": "fourth alt"},
            correct_answer="A", explanation="Because.", topic="T", difficulty="Medium",
            source_section=section, source_page=2 if section else None))
        answers[qid] = "A" if correct else "B"
    return GeneratedQuiz(title="t", topic="t", difficulty="Medium", questions=qs, source_grounding="PDF"), answers


def _attempt(entry, topics, spec, kind="diagnostic", prefix="Q", difficulty="Medium", topic_names=None):
    quiz, answers = _quiz(spec, prefix)
    att = dg.new_attempt(quiz, topics, {"n": len(spec), "difficulty": difficulty, "topics": topic_names or []})
    return dg.complete_attempt(entry, att, answers, QuizEvaluator.evaluate_quiz(quiz, answers), kind=kind)


def _entry():
    return dg.get_document_store({}, "fp", "doc.pdf")


# ===========================================================================
# Weak-topic selection
# ===========================================================================

def test_weak_topics_ranked_first_and_recommended(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False), (PE, False), (MHA, True), (MHA, False), (INTRO, True), (INTRO, True)])
    ranked = ad.rank_practice_topics(e, topics)
    assert [r["topic"] for r in ranked[:3]] == ["Positional Encoding", "Multi-Head Attention", "Introduction to the Transformer"]
    assert [r["status"] for r in ranked[:3]] == ["Weak", "Developing", "Strong"]
    assert all(r["status"] == "Not assessed" for r in ranked[3:])
    assert ad.recommended_topics(ranked) == ["Positional Encoding"]
    assert "Introduction to the Transformer" not in ad.recommended_topics(ranked, limit=5)


def test_single_question_topics_are_tentative(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False)])
    row = next(r for r in ad.rank_practice_topics(e, topics) if r["topic"] == "Positional Encoding")
    assert row["status"] == "Weak (tentative)" and row["sufficient"] is False


def test_evidence_pools_newest_attempts_until_enough(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False)])
    _attempt(e, topics, [(PE, True)], kind="adaptive", prefix="A")
    ev = ad.topic_evidence(e, "Positional Encoding")
    assert ev == {"questions": 2, "earned": 1.0, "attempts_used": 2, "accuracy": 50.0, "sufficient": True}


# ===========================================================================
# Difficulty adaptation
# ===========================================================================

@pytest.mark.parametrize("spec,expected", [
    ([(PE, False), (PE, False), (PE, True)], "Easy"),
    ([(PE, True), (PE, False)], "Medium"),
    ([(PE, True), (PE, True), (PE, True), (PE, False)], "Hard"),
])
def test_difficulty_follows_pooled_accuracy(topics, spec, expected):
    e = _entry()
    _attempt(e, topics, spec)
    assert ad.recommend_difficulty(e, ["Positional Encoding"])[0] == expected


def test_no_difficulty_decision_from_one_question(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False)])
    diff, why = ad.recommend_difficulty(e, ["Positional Encoding"])
    assert diff == "Medium" and "not enough" in why


# ===========================================================================
# Planning, targeting and generation
# ===========================================================================

def test_plan_caps_to_section_capacity(topics):
    pe = next(t for t in topics if t["name"] == "Positional Encoding")
    plan = ad.plan_adaptive_quiz([pe], 5)
    assert plan["count"] == ad.topic_capacity(pe) < 5 and "instead of 5" in plan["message"]


def test_plan_refuses_insufficient_section():
    tiny = {"name": "Tiny", "text": "Too short.", "passages": []}
    plan = ad.plan_adaptive_quiz([tiny], 5)
    assert plan["count"] == 0 and plan["skipped"][0][0] == "Tiny" and "not contain enough" in plan["message"]


def test_topic_document_contains_only_selected_sections(topics, pdf):
    pe = next(t for t in topics if t["name"] == "Positional Encoding")
    doc = ad.build_topic_document([pe])
    assert doc["is_valid"] and "sinusoidal" in doc["text"] and "Multi-Head" not in doc["text"]
    assert all(p["page"] == 2 for p in doc["page_texts"])
    sub_topics = dg.extract_document_topics(doc)
    assert [t["name"] for t in sub_topics] == ["Positional Encoding"]  # heading re-detected, pages kept
    assert sub_topics[0]["pages"] == [2]


def test_run_adaptive_quiz_targets_topic_and_excludes_previous(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False), (PE, False)])
    previous = [q.question for q in e["attempts"][0]["quiz"].questions]
    gen = MagicMock()
    fresh_q = GeneratedQuestion(question_id="Q1", question="Which functions build positional encodings?",
                                question_type="True/False", correct_answer="True", explanation="x",
                                topic="t", difficulty="Easy", source_section=PE, source_page=2)
    gen.generate_quiz.return_value = GeneratedQuiz(title="t", topic="t", difficulty="Easy",
                                                   questions=[fresh_q], source_grounding="PDF")
    pe = next(t for t in topics if t["name"] == "Positional Encoding")
    quiz = ad.run_adaptive_quiz(gen, e, [pe], 2, "Easy", ["True/False"])
    kw = gen.generate_quiz.call_args.kwargs
    assert "Multi-Head" not in kw["pdf_text_or_dict"]["text"] and kw["force_demo"] is False
    assert kw["exclude_questions"] == previous
    assert "Generate 2 questions" in kw["user_prompt"] and "easy difficulty" in kw["user_prompt"]
    assert quiz.questions == [fresh_q]


def test_final_filter_drops_repeats_and_raises_when_nothing_new(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False), (PE, False)])
    old = e["attempts"][0]["quiz"].questions
    gen = MagicMock()
    gen.generate_quiz.return_value = GeneratedQuiz(title="t", topic="t", difficulty="Easy",
                                                   questions=[old[0].model_copy()], source_grounding="PDF")
    pe = next(t for t in topics if t["name"] == "Positional Encoding")
    with pytest.raises(ValueError, match="repeated"):
        ad.run_adaptive_quiz(gen, e, [pe], 1, "Easy", ["MCQ"])


def test_generator_passes_exclusions_to_local_dedup(pdf):
    from dataset import DatasetManager
    from llm_service import LLMService
    from quiz_generator import QuizGenerator
    import local_model_service as lms

    seen = {}

    def fake_local(**kwargs):
        seen.update(kwargs)
        return None, "stop"

    gen = QuizGenerator(DatasetManager("genquiz_dataset.csv"), LLMService(provider="local"))
    with patch("local_model_service.get_adapter_status", return_value={"is_available": True, "adapter_path": "/f"}), \
         patch("local_model_service.generate_quiz_local_batched", side_effect=fake_local):
        with pytest.raises(RuntimeError):
            gen.generate_quiz(pdf, "Generate 2 questions. Include 2 MCQ questions. Use easy difficulty.",
                              exclude_questions=["Old question about positional encodings?"])
    assert seen["exclude_questions"] == ["Old question about positional encodings?"]

    # batched -> per-batch dedup context contains the earlier questions
    captured = {}

    def fake_batch(**kwargs):
        captured["existing"] = [q["question"] for q in kwargs["existing_questions"]]
        return None, "stop"

    with patch("local_model_service.generate_quiz_local", side_effect=fake_batch):
        lms.generate_quiz_local_batched(pdf_context="ctx", target_count=1, target_topic="T", target_diff="Easy",
                                        target_types=["MCQ"], type_counts={"MCQ": 1},
                                        exclude_questions=["Earlier question?"])
    assert captured["existing"] == ["Earlier question?"]


# ===========================================================================
# Progress, missing metadata, empty results, multiple attempts
# ===========================================================================

def test_improvement_across_multiple_attempts(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False), (PE, False), (MHA, True), (MHA, True)])
    _attempt(e, topics, [(PE, True), (PE, False)], kind="adaptive", prefix="A", topic_names=["Positional Encoding"])
    _attempt(e, topics, [(PE, True), (PE, True)], kind="adaptive", prefix="B", topic_names=["Positional Encoding"])
    p = ad.compute_progress(e, topics)
    rows = {r["topic"]: r for r in p["topics"]}
    pe = rows["Positional Encoding"]
    assert (pe["diagnostic"], pe["latest"], pe["change"], pe["attempts"]) == (0.0, 100.0, 100.0, 3)
    assert pe["progress"] == "Improved"
    assert rows["Multi-Head Attention"]["progress"] == "Strong"
    assert rows["Feed-Forward Networks and Residual Connections"]["progress"] == "Not assessed"
    assert p["initial_diagnostic_score"] == 50.0 and p["latest_adaptive_score"] == 100.0
    assert (p["diagnostic_attempts"], p["adaptive_attempts"]) == (1, 2)
    assert [h["Type"] for h in p["history"]] == ["Diagnostic", "Adaptive", "Adaptive"]
    assert "Positional Encoding" in p["improved"]


@pytest.mark.parametrize("initial,latest,tentative,expected", [
    (80, 90, False, "Strong"), (40, 50, False, "Improving"), (60, 50, False, "Declined"),
    (50, 52, False, "No change"), (None, 40, False, "New: Weak"), (0, 100, True, "Improved (tentative)"),
    (50, None, False, "Not assessed"),
])
def test_progress_labels(initial, latest, tentative, expected):
    assert ad.progress_label(initial, latest, tentative) == expected


def test_missing_topic_metadata_does_not_change_topic_scores(topics):
    e = _entry()
    _attempt(e, topics, [(PE, False), (PE, False)])
    _attempt(e, topics, [(None, True), (None, True)], kind="adaptive", prefix="U")  # unmappable questions
    p = ad.compute_progress(e, topics)
    pe = next(r for r in p["topics"] if r["topic"] == "Positional Encoding")
    assert pe["latest"] == 0.0 and pe["attempts"] == 1
    assert e["adaptive_attempts"][0]["analysis"]["unmapped_questions"] == 2


def test_empty_diagnostic_results(topics):
    e = _entry()
    _attempt(e, topics, [])
    ranked = ad.rank_practice_topics(e, topics)
    assert all(r["status"] == "Not assessed" for r in ranked) and ad.recommended_topics(ranked) == []
    p = ad.compute_progress(e, topics)
    assert p["initial_diagnostic_score"] == 0.0 and all(r["progress"] == "Not assessed" for r in p["topics"])
    assert ad.recommend_difficulty(e, ["Positional Encoding"])[0] == "Medium"


def test_progress_with_no_attempts_or_topics():
    p = ad.compute_progress(_entry(), [])
    assert p["initial_diagnostic_score"] is None and p["topics"] == [] and p["next_topic"] is None


# ===========================================================================
# Session state and PDF switching
# ===========================================================================

def test_adaptive_attempts_stored_separately(topics):
    e = _entry()
    e["adaptive_active"] = dg.new_attempt(_quiz([(PE, True)])[0], topics, {"n": 1, "difficulty": "Easy"})
    _attempt(e, topics, [(PE, True)], kind="adaptive")
    assert len(e["adaptive_attempts"]) == 1 and e["attempts"] == [] and e["adaptive_active"] is None
    assert e["adaptive_attempts"][0]["kind"] == "adaptive"


def test_old_store_entries_are_upgraded():
    store = {"fp": {"doc_name": "a.pdf", "attempts": [], "active": None}}
    entry = dg.get_document_store(store, "fp")
    assert entry["adaptive_attempts"] == [] and entry["adaptive_active"] is None


def test_switching_pdfs_keeps_histories_separate(topics):
    store = {}
    a = dg.get_document_store(store, "docA", "a.pdf")
    b = dg.get_document_store(store, "docB", "b.pdf")
    _attempt(a, topics, [(PE, False), (PE, False)])
    _attempt(a, topics, [(PE, True), (PE, True)], kind="adaptive", prefix="A")
    assert ad.compute_progress(b, topics)["adaptive_attempts"] == 0
    assert ad.previous_question_texts(b) == []
    assert len(ad.previous_question_texts(dg.get_document_store(store, "docA"))) == 4


# ===========================================================================
# Streamlit rendering (headless)
# ===========================================================================

def _app(pdf, entry=None):
    from streamlit.testing.v1 import AppTest
    from conversational_agent import get_initial_conversation_state
    at = AppTest.from_file(APP, default_timeout=120)
    conv = get_initial_conversation_state()
    conv["current_doc_name"] = "attention.pdf"
    at.session_state["extracted_pdf_data"] = pdf
    at.session_state["conversation_state"] = conv
    if entry is not None:
        at.session_state["diagnostic_store"] = {dg.document_fingerprint(pdf, "attention.pdf"): entry}
    return at


def test_tab_requires_diagnostic_first(pdf):
    at = _app(pdf).run()
    assert not at.exception
    assert any("Complete a Diagnostic Assessment" in i.value for i in at.info)


def test_tab_renders_recommendations_and_progress(pdf, topics):
    e = {"doc_name": "attention.pdf", "attempts": [], "active": None}
    e = dg.get_document_store({"x": e}, "x")
    _attempt(e, topics, [(PE, False), (PE, False), (MHA, True), (MHA, True)])
    _attempt(e, topics, [(PE, True), (PE, False)], kind="adaptive", prefix="A", topic_names=["Positional Encoding"])
    at = _app(pdf, e).run()
    assert not at.exception
    ms = next(m for m in at.multiselect if m.label == "Topics to practise")
    assert ms.value == ["Positional Encoding"]  # latest evidence 50% -> still Developing
    assert any(b.label.startswith("🎯 Generate Adaptive Quiz") for b in at.button)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Initial diagnostic"] == "50%" and labels["Latest practice quiz"] == "50%"
    assert labels["Practice attempts"] == "1"


def test_fully_recovered_topic_is_no_longer_recommended(pdf, topics):
    e = dg.get_document_store({}, "x", "attention.pdf")
    _attempt(e, topics, [(PE, False), (PE, False), (MHA, True), (MHA, True)])
    _attempt(e, topics, [(PE, True), (PE, True)], kind="adaptive", prefix="A")
    at = _app(pdf, e).run()
    assert not at.exception
    assert next(m for m in at.multiselect if m.label == "Topics to practise").value == []
    assert any("No Weak or Developing topics" in s.value for s in at.success)


def test_tab_renders_active_practice_quiz(pdf, topics):
    e = dg.get_document_store({}, "x", "attention.pdf")
    _attempt(e, topics, [(PE, False), (PE, False)])
    e["adaptive_active"] = dg.new_attempt(_quiz([(PE, True), (PE, True)], "N")[0], topics,
                                          {"n": 2, "difficulty": "Easy", "topics": ["Positional Encoding"]})
    at = _app(pdf, e)
    at.session_state["adaptive_notices"] = ["The selected section(s) contain enough material for about 2 distinct question(s)"]
    at.run()
    assert not at.exception
    assert any(b.label.startswith("✅ Submit Practice Quiz") for b in at.button)
    assert any("about 2 distinct question" in i.value for i in at.info)


def test_tentative_topics_are_labelled_in_strong_list(pdf, topics):
    e = dg.get_document_store({}, "x", "attention.pdf")
    _attempt(e, topics, [(PE, True), (MHA, True), (MHA, True)])
    at = _app(pdf, e).run()
    assert not at.exception
    md = [m.value for m in at.markdown]
    assert any(v == "- Positional Encoding *(tentative)*" for v in md)
    assert any(v == "- Multi-Head Attention" for v in md)
