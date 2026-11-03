"""
test_conversational_quiz.py - Comprehensive Unit and Integration Tests for Phase 3:
Conversational AI Quiz Experience.

Covers:
1. Session state initialization (get_initial_conversation_state).
2. Conversation history persistence and bounding (bound_conversation_history).
3. Document fingerprinting and state reset / isolation (compute_document_fingerprint, handle_document_change).
4. Intent classification across all 8 supported intents:
   - CREATE_QUIZ
   - ADD_QUESTIONS
   - CHANGE_DIFFICULTY
   - CHANGE_TYPES
   - FOCUS_TOPIC
   - EXPLAIN_ANSWER
   - DOCUMENT_QA
   - AMBIGUOUS
5. Educational explanation formatting without quiz mutation (format_explanation_response).
6. ADD_QUESTIONS merging, deduplication, and 50-question ceiling enforcement.
7. Parameter preservation across conversational turns.
8. Streamlit AppTest integration: verifies tabs, chat container, chat input, and quick buttons.
"""

import pytest
from conversational_agent import (
    IntentType,
    ParsedIntent,
    get_initial_conversation_state,
    ensure_conversation_state,
    bound_conversation_history,
    compute_document_fingerprint,
    handle_document_change,
    classify_intent,
    format_explanation_response,
    handle_conversational_turn,
)
from quiz_generator import (
    GeneratedQuiz,
    GeneratedQuestion,
    QuizGenerator,
    MAX_SUPPORTED_QUESTIONS,
)
from dataset import DatasetManager
from llm_service import LLMService


# ==============================================================================
# FIXTURES
# ==============================================================================

@pytest.fixture
def sample_quiz():
    """Returns a realistic 3-question GeneratedQuiz."""
    q1 = GeneratedQuestion(
        question_id="Q1",
        question="What is the computational complexity of self-attention per layer?",
        question_type="MCQ",
        options={
            "A": "O(n^2 * d)",
            "B": "O(n * d^2)",
            "C": "O(n)",
            "D": "O(d)",
        },
        correct_answer="A",
        explanation="Self-attention computes dot products between all pairs of n tokens, yielding O(n^2 * d).",
        topic="Transformers",
        difficulty="Medium",
        source_page=4,
        source_section="Complexity Analysis",
    )
    q2 = GeneratedQuestion(
        question_id="Q2",
        question="Multi-head attention allows the model to jointly attend to information from different representation subspaces.",
        question_type="True/False",
        options={"A": "True", "B": "False"},
        correct_answer="A",
        explanation="Section 3.2.2 explains multi-head attention enables attending to different subspaces.",
        topic="Transformers",
        difficulty="Easy",
        source_page=5,
        source_section="Multi-Head Attention",
    )
    q3 = GeneratedQuestion(
        question_id="Q3",
        question="Why are positional encodings injected into the input embeddings?",
        question_type="Short Answer",
        options=None,
        correct_answer="To supply sequence order information since the architecture contains no recurrence or convolution.",
        explanation="Positional encodings provide order information to the non-recurrent Transformer.",
        topic="Transformers",
        difficulty="Hard",
        source_page=6,
        source_section="Positional Encoding",
    )
    return GeneratedQuiz(
        title="Attention and Transformers Assessment",
        topic="Transformers",
        difficulty="Medium",
        questions=[q1, q2, q3],
        source_grounding="attention_and_transformers.pdf",
        dataset_example_ids=["E01", "E02", "E03"],
        is_demo_mode=False,
        generation_note="Verified 3-item quiz.",
        selected_sections=["Complexity Analysis", "Multi-Head Attention", "Positional Encoding"],
    )


@pytest.fixture
def sample_pdf_data():
    """Returns a realistic extracted_pdf_data dictionary."""
    return {
        "is_valid": True,
        "page_count": 8,
        "final_char_count": 12500,
        "preview": "Attention Is All You Need. The dominant sequence transduction models are based on complex recurrent or convolutional neural networks...",
        "page_texts": {
            1: "Attention Is All You Need. Vaswani et al. 2017.",
            4: "Complexity Analysis. Self-attention has O(n^2 * d) per layer complexity.",
            5: "Multi-Head Attention. Allows the model to attend to information from different representation subspaces.",
            6: "Positional Encoding. Added to embeddings so model has information about sequence order.",
        },
        "sections": {
            "Complexity Analysis": [4],
            "Multi-Head Attention": [5],
            "Positional Encoding": [6],
        },
        "truncated": False,
        "error_message": None,
    }


# ==============================================================================
# 1. STATE INITIALIZATION & BOUNDING TESTS
# ==============================================================================

def test_initial_conversation_state_structure():
    """Verifies default conversation state schema, greeting message, and configuration."""
    state = get_initial_conversation_state()
    assert isinstance(state, dict)
    assert "messages" in state
    assert len(state["messages"]) == 1
    assert state["messages"][0]["role"] == "assistant"
    assert "Welcome to GenQuiz" in state["messages"][0]["content"]

    assert state["current_doc_hash"] is None
    assert state["current_doc_name"] is None
    assert state["current_topic"] == "General PDF Content"
    assert state["current_difficulty"] == "Medium"
    assert isinstance(state["current_types"], list)
    assert state["target_count"] == 5
    assert state["generated_questions_history"] == []
    assert state["last_intent"] is None


def test_bound_conversation_history():
    """Verifies that conversation history is bounded without dropping the initial greeting."""
    state = get_initial_conversation_state()
    initial_greeting = state["messages"][0]["content"]

    # Add 30 turns
    for i in range(30):
        state["messages"].append({"role": "user", "content": f"User query {i}"})
        state["messages"].append({"role": "assistant", "content": f"Assistant response {i}"})

    assert len(state["messages"]) == 61
    bound_conversation_history(state, max_messages=20)

    # Must preserve initial greeting at index 0 and have exactly max_messages
    assert len(state["messages"]) == 20
    assert state["messages"][0]["content"] == initial_greeting
    assert state["messages"][-1]["content"] == "Assistant response 29"


# ==============================================================================
# 2. DOCUMENT FINGERPRINTING & ISOLATION TESTS
# ==============================================================================

def test_compute_document_fingerprint(sample_pdf_data):
    """Verifies fingerprint computation and stability."""
    fp1 = compute_document_fingerprint(sample_pdf_data, "paper.pdf")
    fp2 = compute_document_fingerprint(sample_pdf_data, "paper.pdf")
    assert fp1 == fp2
    assert "paper.pdf" in fp1
    assert "8" in fp1  # page count

    # Different filename or invalid dict
    fp_diff = compute_document_fingerprint(sample_pdf_data, "another.pdf")
    assert fp1 != fp_diff

    assert compute_document_fingerprint(None) is None
    assert compute_document_fingerprint({"is_valid": False}) is None


def test_handle_document_change_detection_and_isolation(sample_pdf_data):
    """Verifies that uploading a new document isolates state and resets history."""
    state = get_initial_conversation_state()

    fp_doc1 = compute_document_fingerprint(sample_pdf_data, "transformers.pdf")
    changed = handle_document_change(state, fp_doc1, "transformers.pdf")
    assert not changed  # Initial document set, not a change from previous
    assert state["current_doc_hash"] == fp_doc1

    # Upload same document again -> No change
    changed_same = handle_document_change(state, fp_doc1, "transformers.pdf")
    assert not changed_same

    # Upload new document -> State reset and notification message appended
    doc2_data = dict(sample_pdf_data)
    doc2_data["preview"] = "Convolutional Neural Networks for Image Recognition..."
    doc2_data["final_char_count"] = 8000
    fp_doc2 = compute_document_fingerprint(doc2_data, "resnet.pdf")

    changed_new = handle_document_change(state, fp_doc2, "resnet.pdf")
    assert changed_new is True
    assert state["current_doc_hash"] == fp_doc2
    assert state["current_doc_name"] == "resnet.pdf"
    assert state["generated_questions_history"] == []

    # Check notification in messages
    last_msg = state["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert "New document detected" in last_msg["content"]
    assert "resnet.pdf" in last_msg["content"]


# ==============================================================================
# 3. INTENT CLASSIFICATION TESTS (ALL 8 INTENTS)
# ==============================================================================

def test_classify_intent_create_quiz():
    """Verifies CREATE_QUIZ classification for initial generation prompts."""
    # Count + type + doc prompt
    p1 = classify_intent("Create 10 MCQs from this PDF", has_quiz=False, has_doc=True)
    assert p1.intent == IntentType.CREATE_QUIZ
    assert p1.count == 10
    assert p1.question_types == ["MCQ"]

    # Natural language topic + count
    p2 = classify_intent("Generate 5 questions about Transformers", has_quiz=True, has_doc=True)
    assert p2.intent == IntentType.CREATE_QUIZ
    assert p2.count == 5
    assert "Transformers" in p2.topic

    # Explicit create with difficulty
    p3 = classify_intent("Create 8 hard questions on Attention", has_quiz=True, has_doc=True)
    assert p3.intent == IntentType.CREATE_QUIZ
    assert p3.count == 8
    assert p3.difficulty == "Hard"

    # Explicit creation using "Make 3 hard questions on Attention"
    p4 = classify_intent("Make 3 hard questions on Attention", has_quiz=True, has_doc=True)
    assert p4.intent == IntentType.CREATE_QUIZ
    assert p4.count == 3
    assert p4.difficulty == "Hard"
    assert "Attention" in p4.topic


def test_classify_intent_add_questions():
    """Verifies ADD_QUESTIONS classification when a quiz is already active."""
    # Additional questions
    p1 = classify_intent("Generate 5 additional questions", has_quiz=True, has_doc=True)
    assert p1.intent == IntentType.ADD_QUESTIONS
    assert p1.count == 5

    # Add with specific type
    p2 = classify_intent("Add 3 more MCQs", has_quiz=True, has_doc=True)
    assert p2.intent == IntentType.ADD_QUESTIONS
    assert p2.count == 3
    assert p2.question_types == ["MCQ"]

    # Add N questions
    p3 = classify_intent("Add 4 questions", has_quiz=True, has_doc=True)
    assert p3.intent == IntentType.ADD_QUESTIONS
    assert p3.count == 4

    # Give me more
    p4 = classify_intent("Give me 5 more", has_quiz=True, has_doc=True)
    assert p4.intent == IntentType.ADD_QUESTIONS
    assert p4.count == 5


def test_classify_intent_change_difficulty():
    """Verifies CHANGE_DIFFICULTY classification."""
    p_hard = classify_intent("Make the questions more difficult", has_quiz=True, has_doc=True)
    assert p_hard.intent == IntentType.CHANGE_DIFFICULTY
    assert p_hard.difficulty == "Hard"

    # "Make the questions harder" must still classify as CHANGE_DIFFICULTY
    p_harder = classify_intent("Make the questions harder", has_quiz=True, has_doc=True)
    assert p_harder.intent == IntentType.CHANGE_DIFFICULTY
    assert p_harder.difficulty == "Hard"

    # Priority of explicit creation over difficulty patterns:
    p_make5 = classify_intent("Make 5 questions", has_quiz=True, has_doc=True)
    assert p_make5.intent == IntentType.CREATE_QUIZ
    assert p_make5.count == 5

    p_harder_standalone = classify_intent("Make questions harder", has_quiz=True, has_doc=True)
    assert p_harder_standalone.intent == IntentType.CHANGE_DIFFICULTY
    assert p_harder_standalone.difficulty == "Hard"

    p_easy = classify_intent("Make it easier", has_quiz=True, has_doc=True)
    assert p_easy.intent == IntentType.CHANGE_DIFFICULTY
    assert p_easy.difficulty == "Easy"

    p_med = classify_intent("Switch difficulty to medium", has_quiz=True, has_doc=True)
    assert p_med.intent == IntentType.CHANGE_DIFFICULTY
    assert p_med.difficulty == "Medium"


def test_classify_intent_change_types():
    """Verifies CHANGE_TYPES classification."""
    p_tf = classify_intent("Convert the next set into True/False questions", has_quiz=True, has_doc=True)
    assert p_tf.intent == IntentType.CHANGE_TYPES
    assert p_tf.question_types == ["True/False"]

    p_mcq = classify_intent("Give me only MCQs", has_quiz=True, has_doc=True)
    assert p_mcq.intent == IntentType.CHANGE_TYPES
    assert p_mcq.question_types == ["MCQ"]

    p_short = classify_intent("Change to Short Answer questions", has_quiz=True, has_doc=True)
    assert p_short.intent == IntentType.CHANGE_TYPES
    assert p_short.question_types == ["Short Answer"]


def test_classify_intent_focus_topic():
    """Verifies FOCUS_TOPIC classification."""
    # Required topic patterns:
    p_c2 = classify_intent("Cover only Chapter 2", has_quiz=True, has_doc=True)
    assert p_c2.intent == IntentType.FOCUS_TOPIC
    assert "Chapter 2" in p_c2.topic

    p_c3 = classify_intent("Cover Chapter 3", has_quiz=True, has_doc=True)
    assert p_c3.intent == IntentType.FOCUS_TOPIC
    assert "Chapter 3" in p_c3.topic

    p_attn_direct = classify_intent("Focus on Attention", has_quiz=True, has_doc=True)
    assert p_attn_direct.intent == IntentType.FOCUS_TOPIC
    assert "Attention" in p_attn_direct.topic

    p_sec2 = classify_intent("Restrict questions to Section 2", has_quiz=True, has_doc=True)
    assert p_sec2.intent == IntentType.FOCUS_TOPIC
    assert "Section 2" in p_sec2.topic

    p_ch3 = classify_intent("Focus only on Chapter 3", has_quiz=True, has_doc=True)
    assert p_ch3.intent == IntentType.FOCUS_TOPIC
    assert "Chapter 3" in p_ch3.topic

    p_attn = classify_intent("Focus on Attention Mechanism", has_quiz=True, has_doc=True)
    assert p_attn.intent == IntentType.FOCUS_TOPIC
    assert "Attention" in p_attn.topic

    # Avoid incorrectly classifying ordinary document questions as FOCUS_TOPIC:
    p_q1 = classify_intent("What does the document cover regarding Chapter 2?", has_quiz=True, has_doc=True)
    assert p_q1.intent == IntentType.DOCUMENT_QA

    p_q2 = classify_intent("What is covered in Section 3?", has_quiz=True, has_doc=True)
    assert p_q2.intent == IntentType.DOCUMENT_QA

    p_q3 = classify_intent("How does the document focus on attention mechanisms?", has_quiz=True, has_doc=True)
    assert p_q3.intent == IntentType.DOCUMENT_QA


def test_classify_intent_explain_answer():
    """Verifies EXPLAIN_ANSWER classification and question target extraction."""
    # Target Question 2
    p1 = classify_intent("Explain why the answer to question 2 is correct", has_quiz=True, has_doc=True)
    assert p1.intent == IntentType.EXPLAIN_ANSWER
    assert p1.target_question_num == 2

    # Target Question 1 via shorthand "Explain Q1"
    p2 = classify_intent("Explain Q1", has_quiz=True, has_doc=True)
    assert p2.intent == IntentType.EXPLAIN_ANSWER
    assert p2.target_question_num == 1

    # Target Question 3 via "Why is question 3 correct?"
    p3 = classify_intent("Why is question 3 correct?", has_quiz=True, has_doc=True)
    assert p3.intent == IntentType.EXPLAIN_ANSWER
    assert p3.target_question_num == 3


def test_classify_intent_document_qa():
    """Verifies DOCUMENT_QA classification for document queries."""
    p1 = classify_intent("What does the document say about scaled dot-product?", has_quiz=True, has_doc=True)
    assert p1.intent == IntentType.DOCUMENT_QA

    p2 = classify_intent("Explain how self-attention works according to the text", has_quiz=True, has_doc=True)
    assert p2.intent == IntentType.DOCUMENT_QA


def test_classify_intent_ambiguous():
    """Verifies AMBIGUOUS classification for unclear or conversational pleasantries."""
    p = classify_intent("Hello", has_quiz=True, has_doc=True)
    assert p.intent == IntentType.AMBIGUOUS
    assert p.clarification_msg is not None
    assert "help you customize your quiz" in p.clarification_msg


# ==============================================================================
# 4. EXPLAIN_ANSWER EDUCATIONAL FORMATTING TESTS
# ==============================================================================

def test_format_explanation_response_valid(sample_quiz):
    """Verifies explanation formatting with full question context and attribution."""
    # Question 1 (MCQ)
    resp_q1 = format_explanation_response(sample_quiz, 1)
    assert "Explanation for Question 1" in resp_q1
    assert "computational complexity" in resp_q1
    assert "O(n^2 * d)" in resp_q1
    assert "Page 4" in resp_q1
    assert "Complexity Analysis" in resp_q1

    # Question 2 (True/False)
    resp_q2 = format_explanation_response(sample_quiz, 2)
    assert "Explanation for Question 2" in resp_q2
    assert "Multi-Head Attention" in resp_q2
    assert "Page 5" in resp_q2


def test_format_explanation_response_out_of_range(sample_quiz):
    """Verifies graceful handling of non-existent question numbers."""
    resp_invalid = format_explanation_response(sample_quiz, 99)
    assert "Question 99 does not exist" in resp_invalid
    assert "available: Questions 1 to 3" in resp_invalid

    resp_zero = format_explanation_response(sample_quiz, 0)
    assert "Question 0 does not exist" in resp_zero


def test_format_explanation_response_no_quiz():
    """Verifies graceful handling when no quiz exists."""
    resp = format_explanation_response(None, 1)
    assert "No active quiz found" in resp


# ==============================================================================
# 5. CONVERSATIONAL TURN EXECUTION & MERGING TESTS
# ==============================================================================

def test_handle_conversational_turn_explain(sample_quiz, sample_pdf_data):
    """Verifies EXPLAIN_ANSWER turn produces explanation and leaves quiz unchanged."""
    conv_state = get_initial_conversation_state()
    dm = DatasetManager("genquiz_dataset.csv")
    llm = LLMService(provider="demo")
    generator = QuizGenerator(dm, llm)

    msg, returned_quiz = handle_conversational_turn(
        user_message="Explain why the answer to question 2 is correct",
        conv_state=conv_state,
        generator=generator,
        pdf_data=sample_pdf_data,
        current_quiz=sample_quiz,
        force_demo=True,
    )

    assert "Explanation for Question 2" in msg
    assert returned_quiz is sample_quiz  # Quiz object unmodified
    assert len(conv_state["messages"]) == 3  # Initial + user + assistant


def test_handle_conversational_turn_add_questions(sample_quiz, sample_pdf_data):
    """Verifies ADD_QUESTIONS appends questions with contiguous numbering and deduplication."""
    conv_state = get_initial_conversation_state()
    dm = DatasetManager("genquiz_dataset.csv")
    llm = LLMService(provider="demo")
    generator = QuizGenerator(dm, llm)

    orig_count = len(sample_quiz.questions)
    msg, updated_quiz = handle_conversational_turn(
        user_message="Generate 2 additional questions",
        conv_state=conv_state,
        generator=generator,
        pdf_data=sample_pdf_data,
        current_quiz=sample_quiz,
        force_demo=True,
    )

    assert "Added" in msg
    assert updated_quiz is not None
    assert len(updated_quiz.questions) > orig_count

    # Verify contiguous numbering Q1, Q2, Q3, Q4, Q5...
    ids = [q.question_id for q in updated_quiz.questions]
    for idx, qid in enumerate(ids, start=1):
        assert qid == f"Q{idx}"


def test_handle_conversational_turn_50_question_ceiling(sample_pdf_data):
    """Verifies that adding questions strictly respects the 50-question maximum."""
    conv_state = get_initial_conversation_state()
    dm = DatasetManager("genquiz_dataset.csv")
    llm = LLMService(provider="demo")
    generator = QuizGenerator(dm, llm)

    # Construct a synthetic quiz with 50 questions
    mock_questions = [
        GeneratedQuestion(
            question_id=f"Q{i}",
            question=f"Synthetic question {i}?",
            question_type="MCQ",
            options={"A": "1", "B": "2", "C": "3", "D": "4"},
            correct_answer="A",
            explanation="Explanation",
            topic="Transformers",
            difficulty="Medium",
        )
        for i in range(1, MAX_SUPPORTED_QUESTIONS + 1)
    ]
    max_quiz = GeneratedQuiz(
        title="50 Question Quiz",
        topic="Transformers",
        difficulty="Medium",
        questions=mock_questions,
        source_grounding="test.pdf",
        dataset_example_ids=[],
        is_demo_mode=True,
    )

    msg, res_quiz = handle_conversational_turn(
        user_message="Generate 5 additional questions",
        conv_state=conv_state,
        generator=generator,
        pdf_data=sample_pdf_data,
        current_quiz=max_quiz,
        force_demo=True,
    )

    assert "maximum supported limit (50)" in msg
    assert len(res_quiz.questions) == 50


def test_defensive_conversation_state_initialization(sample_quiz, sample_pdf_data):
    """Verifies that conversation state is defensively initialized without crashing or overwriting."""
    # 1. Empty dictionary passed to ensure_conversation_state
    s1 = ensure_conversation_state({})
    assert "messages" in s1 and isinstance(s1["messages"], list)
    assert len(s1["messages"]) == 1
    assert s1["target_count"] == 5
    assert s1["current_topic"] == "General PDF Content"
    assert s1["current_difficulty"] == "Medium"
    assert "MCQ" in s1["current_types"]

    # 2. None messages list restored to defaults
    s2 = ensure_conversation_state({"messages": None})
    assert isinstance(s2["messages"], list)
    assert len(s2["messages"]) == 1

    # 3. Partial state: preserve existing custom values
    s3 = ensure_conversation_state({"current_topic": "Attention Mechanism", "target_count": 8})
    assert s3["current_topic"] == "Attention Mechanism"  # Preserved!
    assert s3["target_count"] == 8                     # Preserved!
    assert len(s3["messages"]) == 1                    # Defaults initialized!

    # 4. handle_conversational_turn with empty state dict
    dm = DatasetManager("genquiz_dataset.csv")
    llm = LLMService(provider="demo")
    generator = QuizGenerator(dm, llm)

    empty_state = {}
    msg, quiz = handle_conversational_turn(
        user_message="Hello",
        conv_state=empty_state,
        generator=generator,
        pdf_data=sample_pdf_data,
        current_quiz=sample_quiz,
        force_demo=True,
    )
    assert "help you customize your quiz" in msg
    assert "messages" in empty_state
    assert len(empty_state["messages"]) == 3  # initial greeting + user + assistant

    # 5. handle_document_change with uninitialized state dict
    raw_state = {}
    handle_document_change(raw_state, "hash_123", "test.pdf")
    assert "messages" in raw_state and isinstance(raw_state["messages"], list)
    assert raw_state["current_doc_hash"] == "hash_123"


# ==============================================================================
# 6. STREAMLIT APPTEST INTEGRATION TESTS
# ==============================================================================

def test_streamlit_app_smoke_test_conversational_tabs():
    """Streamlit smoke test: verifies Conversational Assistant and Classic tabs render."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("../app.py")
    at.run(timeout=15)
    assert not at.exception

    # Check tab labels include conversational assistant
    tab_labels = [t.label for t in at.tabs]
    assert any("Conversational Assistant" in lbl for lbl in tab_labels)
    assert any("Classic Prompt Form" in lbl for lbl in tab_labels)

    # Check chat input is present
    assert len(at.chat_input) >= 1
    assert "Ask GenQuiz" in at.chat_input[0].placeholder
