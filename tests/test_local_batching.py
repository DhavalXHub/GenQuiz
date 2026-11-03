"""
tests/test_local_batching.py - Automated tests for safe local model batch orchestration.

Verifies:
1. Batch planning for 8, 9, 15, and 20 questions.
2. Mixed question-type distribution preservation across batches.
3. No single batch exceeds LOCAL_MAX_QUESTIONS (8).
4. Multi-batch generation via generate_quiz_local_batched (mocked).
5. Duplicate question detection across batches.
6. Progress callback invocation with actual batch numbers.
7. Graceful partial result delivery on batch failure.
8. Complete failure reporting when all batches fail.
9. End-to-end QuizGenerator integration for local batched generation.
"""

from unittest.mock import MagicMock, patch
import pytest

from local_model_service import (
    LOCAL_MAX_QUESTIONS,
    MAX_SUPPORTED_QUESTIONS,
    DEFAULT_MIN_SUCCESS_RATIO,
    get_min_success_ratio,
    split_request_into_batches,
    normalize_question_for_dedup,
    are_questions_duplicate,
    generate_quiz_local,
    generate_quiz_local_batched,
)
from quiz_generator import QuizGenerator, parse_user_prompt, GeneratedQuiz
from dataset import DatasetManager
from llm_service import LLMService


# ===========================================================================
# 1. Batch Planning & Splitting Unit Tests
# ===========================================================================

def test_split_request_8_questions_single_batch():
    """8 questions is exactly at the limit; must produce a single batch of 8."""
    batches = split_request_into_batches(
        target_count=8,
        type_counts={"MCQ": 8},
        target_types=["MCQ"],
        max_batch_size=8,
    )
    assert len(batches) == 1
    assert batches[0]["count"] == 8
    assert batches[0]["type_counts"] == {"MCQ": 8}


def test_split_request_9_questions_two_batches():
    """9 questions exceeds limit; must split into batches of 8 and 1."""
    batches = split_request_into_batches(
        target_count=9,
        type_counts={"MCQ": 9},
        target_types=["MCQ"],
        max_batch_size=8,
    )
    assert len(batches) == 2
    assert batches[0]["count"] == 8
    assert batches[1]["count"] == 1
    assert sum(b["count"] for b in batches) == 9
    assert sum(b["type_counts"].get("MCQ", 0) for b in batches) == 9


def test_split_request_15_questions_two_batches():
    """15 questions must produce batches of 8 and 7."""
    batches = split_request_into_batches(
        target_count=15,
        type_counts={"MCQ": 15},
        target_types=["MCQ"],
        max_batch_size=8,
    )
    assert len(batches) == 2
    assert batches[0]["count"] == 8
    assert batches[1]["count"] == 7
    assert sum(b["count"] for b in batches) == 15
    assert sum(b["type_counts"].get("MCQ", 0) for b in batches) == 15


def test_split_request_20_questions_three_batches():
    """20 questions must produce batches of 8, 8, and 4."""
    batches = split_request_into_batches(
        target_count=20,
        type_counts={"MCQ": 20},
        target_types=["MCQ"],
        max_batch_size=8,
    )
    assert len(batches) == 3
    assert batches[0]["count"] == 8
    assert batches[1]["count"] == 8
    assert batches[2]["count"] == 4
    assert sum(b["count"] for b in batches) == 20
    assert sum(b["type_counts"].get("MCQ", 0) for b in batches) == 20


def test_split_request_mixed_types_preserved():
    """
    9 MCQs and 4 Short-Answer questions (total 13):
    Must split into batches of 8 and 5 while preserving exact totals:
    sum(MCQ) == 9 and sum(Short Answer) == 4.
    """
    batches = split_request_into_batches(
        target_count=13,
        type_counts={"MCQ": 9, "Short Answer": 4},
        target_types=["MCQ", "Short Answer"],
        max_batch_size=8,
    )
    assert len(batches) == 2
    assert batches[0]["count"] == 8
    assert batches[1]["count"] == 5
    assert sum(b["count"] for b in batches) == 13

    total_mcqs = sum(b["type_counts"].get("MCQ", 0) for b in batches)
    total_sa = sum(b["type_counts"].get("Short Answer", 0) for b in batches)
    assert total_mcqs == 9
    assert total_sa == 4


def test_split_request_never_exceeds_max_batch_size():
    """Verify invariant: No planned batch ever exceeds max_batch_size."""
    for count in [1, 5, 8, 9, 15, 16, 20, 25, 30]:
        batches = split_request_into_batches(
            target_count=count,
            type_counts={},
            target_types=["MCQ"],
            max_batch_size=8,
        )
        assert sum(b["count"] for b in batches) == count
        for b in batches:
            assert b["count"] <= 8


# ===========================================================================
# 2. Deduplication Unit Tests
# ===========================================================================

def test_dedup_exact_and_phrasing_variations():
    q1 = "What is the primary role of self-attention in Transformers?"
    q2 = "What is the primary role of self-attention in Transformers?"
    assert are_questions_duplicate(q1, q2) is True

    # Leading phrasing variation ("Which of the following describes...")
    q3 = "Which of the following describes the primary role of self-attention in Transformers?"
    assert are_questions_duplicate(q1, q3) is True

    # Entirely distinct question
    q4 = "How does positional encoding provide sequence order information?"
    assert are_questions_duplicate(q1, q4) is False


# ===========================================================================
# 3. Multi-Batch Local Quiz Generation (Mocked Single-Batch Engine)
# ===========================================================================

def _make_mock_question(idx: int, qtype: str = "MCQ") -> dict:
    if qtype == "MCQ":
        return {
            "question_id": f"Q{idx}",
            "question": f"Question number {idx} regarding transformer attention mechanisms?",
            "question_type": "MCQ",
            "options": {
                "A": f"Distinct specific choice Alpha {idx}",
                "B": f"Distinct specific choice Beta {idx}",
                "C": f"Distinct specific choice Gamma {idx}",
                "D": f"Distinct specific choice Delta {idx}",
            },
            "correct_answer": "A",
            "explanation": f"Detailed educational explanation for question {idx}.",
            "topic": "Transformers",
            "difficulty": "Medium",
        }
    return {
        "question_id": f"Q{idx}",
        "question": f"Question number {idx} regarding transformer attention mechanisms?",
        "question_type": "Short Answer",
        "options": None,
        "correct_answer": f"Specific grounded answer phrase {idx}",
        "explanation": f"Detailed educational explanation for question {idx}.",
        "topic": "Transformers",
        "difficulty": "Medium",
    }


def test_generate_quiz_local_batched_15_questions():
    """15 questions: executes 2 batches (8 + 7) and delivers 15 questions."""
    call_counts = []

    def fake_generate_quiz_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        call_counts.append(cnt)
        # Ensure single-batch limit was respected
        assert cnt <= LOCAL_MAX_QUESTIONS
        qs = [_make_mock_question(start + i) for i in range(cnt)]
        return {"title": "Test", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Sample context about transformers attention.",
            target_count=15,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 15},
            adapter_path="/fake/adapter",
        )

    assert err is None
    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 15
    assert call_counts == [8, 7]
    # Verify sequential IDs Q1 to Q15
    expected_ids = [f"Q{i}" for i in range(1, 16)]
    assert [q["question_id"] for q in quiz_dict["questions"]] == expected_ids


def test_generate_quiz_local_batched_20_questions():
    """20 questions: executes 3 batches (8 + 8 + 4) and delivers 20 questions."""
    call_counts = []

    def fake_generate_quiz_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        call_counts.append(cnt)
        assert cnt <= LOCAL_MAX_QUESTIONS
        qs = [_make_mock_question(start + i) for i in range(cnt)]
        return {"title": "Test", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Sample context about transformers.",
            target_count=20,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 20},
            adapter_path="/fake/adapter",
        )

    assert err is None
    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 20
    assert call_counts == [8, 8, 4]


def test_generate_quiz_local_batched_mixed_types():
    """9 MCQs + 4 Short Answer (13 total): delivers 9 MCQs and 4 Short Answer."""
    def fake_generate_quiz_local(**kwargs):
        cnt = kwargs["target_count"]
        tcounts = kwargs.get("type_counts", {})
        start = kwargs.get("start_idx", 1)
        qs = []
        i = 0
        for qt, qcnt in tcounts.items():
            for _ in range(qcnt):
                qs.append(_make_mock_question(start + i, qtype=qt))
                i += 1
        return {"title": "Test", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Sample context about transformers.",
            target_count=13,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ", "Short Answer"],
            type_counts={"MCQ": 9, "Short Answer": 4},
            adapter_path="/fake/adapter",
        )

    assert err is None
    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 13
    mcqs = [q for q in quiz_dict["questions"] if q["question_type"] == "MCQ"]
    sas = [q for q in quiz_dict["questions"] if q["question_type"] == "Short Answer"]
    assert len(mcqs) == 9
    assert len(sas) == 4


def test_generate_quiz_local_batched_progress_callback():
    """Progress callback is called for each batch with accurate batch numbering."""
    progress_calls = []

    def on_progress(batch_num, total_batches, msg):
        progress_calls.append((batch_num, total_batches, msg))

    def fake_generate_quiz_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        qs = [_make_mock_question(start + i) for i in range(cnt)]
        return {"title": "Test", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        generate_quiz_local_batched(
            pdf_context="Context",
            target_count=15,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 15},
            adapter_path="/fake",
            progress_callback=on_progress,
        )

    assert len(progress_calls) == 2
    assert progress_calls[0][0] == 1
    assert progress_calls[0][1] == 2
    assert progress_calls[1][0] == 2
    assert progress_calls[1][1] == 2


def test_generate_quiz_local_batched_partial_failure():
    """Batch 1 succeeds, Batch 2 fails -> delivers partial results with informative error."""
    call_idx = 0

    def fake_generate_quiz_local(**kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            cnt = kwargs["target_count"]
            qs = [_make_mock_question(i + 1) for i in range(cnt)]
            return {"title": "Test", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None
        else:
            return None, "LOCAL_CUDA_OOM: GPU memory exhausted."

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=15,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 15},
            adapter_path="/fake",
        )

    # Partial results returned
    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 8
    assert err is not None
    assert "Partial generation" in err
    assert "Batch 2" in err


def test_generate_quiz_local_batched_all_batches_fail():
    """All batches fail -> returns None and clear error message."""
    def fake_generate_quiz_local(**kwargs):
        return None, "LOCAL_INFERENCE_ERROR: Model failure"

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_quiz_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=15,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 15},
            adapter_path="/fake",
        )

    assert quiz_dict is None
    assert err is not None
    assert "failed for all batches" in err


# ===========================================================================
# 4. End-to-End QuizGenerator Integration
# ===========================================================================

def test_quiz_generator_local_batched_15_mcqs():
    """QuizGenerator in local mode requests 15 MCQs, batches them safely, and delivers GeneratedQuiz."""
    dm = DatasetManager("genquiz_dataset.csv")
    llm = LLMService(api_key=None, provider="local")

    def fake_generate_quiz_local_batched(**kwargs):
        cnt = kwargs["target_count"]
        qs = [_make_mock_question(i + 1) for i in range(cnt)]
        return {"title": "Transformers Assessment", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    gen = QuizGenerator(dm, llm)
    with patch("local_model_service.get_adapter_status", return_value={"is_available": True, "adapter_path": "/fake"}), \
         patch("local_model_service.generate_quiz_local_batched", side_effect=fake_generate_quiz_local_batched):
        quiz = gen.generate_quiz(
            pdf_text_or_dict="The Transformer relies on self-attention mechanisms to model contextual representations.",
            user_prompt="Generate 15 MCQs about Transformers. Use medium difficulty.",
            force_demo=False,
        )

    assert isinstance(quiz, GeneratedQuiz)
    assert len(quiz.questions) == 15
    assert quiz.topic == "Transformers"
    assert quiz.is_demo_mode is False
    assert all(q.question_type == "MCQ" for q in quiz.questions)
    assert quiz.questions[0].question_id == "Q1"
    assert quiz.questions[14].question_id == "Q15"


# ===========================================================================
# 5. Phase 2A: Generation Reliability, Partial Recovery & Question Progress
# ===========================================================================

def test_generate_quiz_local_partial_recovery_one_fails():
    """When 1 question fails retries in a 4-question batch, remaining 3 valid questions are delivered."""
    call_counts = {}

    def fake_generate_single(context, topic, qtype, difficulty, bloom_level, model, tokenizer, **kwargs):
        call_counts[context] = call_counts.get(context, 0) + 1
        # Fail the 2nd question on all attempts
        if "passage 2" in context:
            return None, "LOCAL_INVALID_JSON: Unable to parse JSON response"
        idx = 1 if "passage 1" in context else (3 if "passage 3" in context else 4)
        return _make_mock_question(idx), None

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 2 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 3 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 4 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", side_effect=fake_generate_single):
        quiz_dict, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=4,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 4},
            adapter_path="/fake",
        )

    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 3
    # Contiguous renumbering: Q1, Q2, Q3 (not Q1, Q3, Q4)
    q_ids = [q["question_id"] for q in quiz_dict["questions"]]
    assert q_ids == ["Q1", "Q2", "Q3"]
    # Descriptive error summary
    assert err is not None
    assert "Partial generation: Produced 3 of 4 requested questions" in err
    assert "Question 2" in err


def test_generate_quiz_local_threshold_enforcement_below():
    """When successful questions fall below threshold (e.g. 1 of 4 < 50%), generation fails cleanly."""
    def fake_generate_single(context, topic, qtype, difficulty, bloom_level, model, tokenizer, **kwargs):
        # Only passage 1 succeeds
        if "passage 1" in context:
            return _make_mock_question(1), None
        return None, "LOCAL_EXTRACTION_FAILED: Model produced empty output"

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 2 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 3 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 4 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", side_effect=fake_generate_single):
        quiz_dict, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=4,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 4},
            adapter_path="/fake",
        )

    assert quiz_dict is None
    assert err is not None
    assert "returned only 1 of 4 requested questions" in err
    assert "below threshold of 2 required" in err


def test_generate_quiz_local_custom_min_success_ratio():
    """Configurable min_success_ratio allows custom tolerance thresholds."""
    def fake_generate_single(context, topic, qtype, difficulty, bloom_level, model, tokenizer, **kwargs):
        # Passages 1 and 2 succeed, passages 3, 4, 5 fail
        if "passage 1" in context:
            return _make_mock_question(1), None
        elif "passage 2" in context:
            return _make_mock_question(2), None
        return None, "LOCAL_INFERENCE_TIMEOUT"

    mock_paragraphs = "\n\n".join(
        [f"This is passage {i} with detailed transformer text to ensure valid length." for i in range(1, 6)]
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", side_effect=fake_generate_single):

        # Test A: min_success_ratio=0.3 -> ceil(5 * 0.3) = 2 required. 2 succeed -> Success!
        quiz_a, err_a = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=5,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 5},
            adapter_path="/fake",
            min_success_ratio=0.3,
        )
        assert quiz_a is not None
        assert len(quiz_a["questions"]) == 2
        assert [q["question_id"] for q in quiz_a["questions"]] == ["Q1", "Q2"]
        assert err_a is not None
        assert "Partial generation: Produced 2 of 5" in err_a

        # Test B: min_success_ratio=0.7 -> ceil(5 * 0.7) = 4 required. 2 succeed -> Failure!
        quiz_b, err_b = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=5,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 5},
            adapter_path="/fake",
            min_success_ratio=0.7,
        )
        assert quiz_b is None
        assert err_b is not None
        assert "returned only 2 of 5" in err_b
        assert "below threshold of 4 required" in err_b


def test_min_success_ratio_env_var(monkeypatch):
    """LOCAL_MIN_SUCCESS_RATIO environment variable is respected when set."""
    monkeypatch.setenv("LOCAL_MIN_SUCCESS_RATIO", "0.75")
    assert get_min_success_ratio() == 0.75

    monkeypatch.setenv("LOCAL_MIN_SUCCESS_RATIO", "invalid")
    assert get_min_success_ratio() == DEFAULT_MIN_SUCCESS_RATIO


def test_question_level_progress_reporting():
    """Progress callback receives granular question-level updates and retry events."""
    calls = []

    def on_progress(current, total, msg, stage="progress", **extra):
        calls.append({"current": current, "total": total, "msg": msg, "stage": stage, "extra": extra})

    call_attempt = 0

    def fake_generate_single(context, topic, qtype, difficulty, bloom_level, model, tokenizer, **kwargs):
        nonlocal call_attempt
        call_attempt += 1
        if "passage 1" in context:
            return _make_mock_question(1), None
        else:
            # Question 2 fails on first attempt, succeeds on second (retry)
            if call_attempt == 2:
                return None, "LOCAL_INVALID_JSON: Retry required"
            return _make_mock_question(2), None

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 2 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", side_effect=fake_generate_single):
        quiz, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=2,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 2},
            adapter_path="/fake",
            progress_callback=on_progress,
        )

    assert quiz is not None
    assert err is None

    stages = [c["stage"] for c in calls]
    assert "question" in stages
    assert "validated" in stages
    assert "retry" in stages
    assert "summary" in stages

    # Check that retry event message mentions attempt 2
    retry_events = [c for c in calls if c["stage"] == "retry"]
    assert len(retry_events) >= 1
    assert "attempt 2" in retry_events[0]["msg"]

    # Check summary message
    summary_events = [c for c in calls if c["stage"] == "summary"]
    assert len(summary_events) == 1
    assert "Generated 2 of 2 questions" in summary_events[0]["msg"]


def test_legacy_3_arg_progress_callback_compatibility():
    """Legacy 3-argument callbacks (current, total, msg) work seamlessly without errors."""
    calls = []

    def legacy_callback(current, total, msg):
        calls.append((current, total, msg))

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 2 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", return_value=(_make_mock_question(1), None)):
        quiz, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=2,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 2},
            adapter_path="/fake",
            progress_callback=legacy_callback,
        )

    assert quiz is not None
    assert len(calls) > 0
    # Messages were received
    assert any("Generating question 1" in c[2] for c in calls)
    assert any("Question 1 validated" in c[2] for c in calls)


def test_progress_callback_exception_safety():
    """A crashing progress callback does not disrupt quiz generation."""
    def broken_callback(current, total, msg):
        raise ZeroDivisionError("Simulated UI callback failure")

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", return_value=(_make_mock_question(1), None)):
        quiz, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=1,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 1},
            adapter_path="/fake",
            progress_callback=broken_callback,
        )

    # Generation succeeded completely despite crashing callback
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 1


def test_batched_multi_partial_recovery_contiguous_ids():
    """Batched generation aggregates partial successes across batches and renumbers cleanly."""
    call_idx = 0

    def fake_generate_local(**kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            # Batch 1: returns 6 of 8 questions
            qs = [_make_mock_question(i + 1) for i in range(6)]
            return {
                "title": "Batch 1",
                "topic": "Transformers",
                "difficulty": "Medium",
                "questions": qs,
            }, "Partial generation: Produced 6 of 8 requested questions."
        else:
            # Batch 2: returns 5 of 7 questions
            qs = [_make_mock_question(i + 7) for i in range(5)]
            return {
                "title": "Batch 2",
                "topic": "Transformers",
                "difficulty": "Medium",
                "questions": qs,
            }, "Partial generation: Produced 5 of 7 requested questions."

    with patch("local_model_service.generate_quiz_local", side_effect=fake_generate_local):
        quiz_dict, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=15,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 15},
            adapter_path="/fake",
        )

    assert quiz_dict is not None
    assert len(quiz_dict["questions"]) == 11
    # Contiguous IDs Q1 through Q11
    expected_ids = [f"Q{i}" for i in range(1, 12)]
    actual_ids = [q["question_id"] for q in quiz_dict["questions"]]
    assert actual_ids == expected_ids
    assert err is not None
    assert "Partial generation: Produced 11 of 15" in err


def test_duplicate_question_rejected_during_partial_recovery():
    """Duplicate questions generated during a batch are rejected and not included in partial recovery."""
    def fake_generate_single(context, topic, qtype, difficulty, bloom_level, model, tokenizer, **kwargs):
        if "passage 1" in context:
            return {
                "question_id": "Q1",
                "question": "What is the primary role of self-attention in the transformer architecture?",
                "question_type": "MCQ",
                "options": {
                    "A": "Capture token relationships across positions",
                    "B": "Calculate convolutional strides",
                    "C": "Filter recurrent hidden states",
                    "D": "Normalize activation variance",
                },
                "correct_answer": "A",
                "explanation": "Self-attention models token relationships.",
                "topic": "Transformers",
                "difficulty": "Medium",
            }, None
        elif "passage 2" in context:
            # Duplicate of question 1
            return {
                "question_id": "Q2",
                "question": "What is the primary role of self-attention in the transformer architecture?",
                "question_type": "MCQ",
                "options": {
                    "A": "Capture token relationships across positions",
                    "B": "Calculate convolutional strides",
                    "C": "Filter recurrent hidden states",
                    "D": "Normalize activation variance",
                },
                "correct_answer": "A",
                "explanation": "Self-attention models token relationships.",
                "topic": "Transformers",
                "difficulty": "Medium",
            }, None
        else:
            # Distinct question 3
            return {
                "question_id": "Q3",
                "question": "Why are positional encodings added to the input embeddings?",
                "question_type": "MCQ",
                "options": {
                    "A": "To inject information about token order",
                    "B": "To increase matrix dimensionality",
                    "C": "To prevent overfitting",
                    "D": "To replace layer normalization",
                },
                "correct_answer": "A",
                "explanation": "Positional encodings provide order.",
                "topic": "Transformers",
                "difficulty": "Medium",
            }, None

    mock_paragraphs = (
        "This is passage 1 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 2 with detailed transformer text to ensure valid length.\n\n"
        "This is passage 3 with detailed transformer text to ensure valid length."
    )

    with patch("local_model_service.load_cached_peft_model", return_value=(MagicMock(), MagicMock())), \
         patch("local_model_service.generate_single_question_local", side_effect=fake_generate_single):
        quiz_dict, err = generate_quiz_local(
            pdf_context=mock_paragraphs,
            target_count=3,
            target_topic="Transformers",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 3},
            adapter_path="/fake",
        )

    assert quiz_dict is not None
    # Question 2 was rejected as duplicate, so only 2 questions delivered
    assert len(quiz_dict["questions"]) == 2
    # Renumbered contiguously
    assert quiz_dict["questions"][0]["question_id"] == "Q1"
    assert quiz_dict["questions"][1]["question_id"] == "Q2"
    # Neither question is a duplicate of the other
    q_texts = [q["question"] for q in quiz_dict["questions"]]
    assert len(set(q_texts)) == 2
    assert "positional encodings" in q_texts[1]
    assert err is not None
    assert "Duplicate question generated" in err


# ===========================================================================
# 6. Phase 2B: Up to 50 Questions with Intelligent Batching
# ===========================================================================

def test_phase_2b_batch_planning_counts():
    """Verify batch planning for 1, 8, 9, 30, 50, and rejection of 51 questions."""
    # 1 question -> 1 batch of 1
    b1 = split_request_into_batches(1, {"MCQ": 1}, ["MCQ"])
    assert len(b1) == 1
    assert b1[0]["count"] == 1
    assert b1[0]["start_idx"] == 1

    # 8 questions -> 1 batch of 8
    b8 = split_request_into_batches(8, {"MCQ": 8}, ["MCQ"])
    assert len(b8) == 1
    assert b8[0]["count"] == 8
    assert b8[0]["start_idx"] == 1

    # 9 questions -> 2 batches: 8 and 1
    b9 = split_request_into_batches(9, {"MCQ": 9}, ["MCQ"])
    assert len(b9) == 2
    assert [b["count"] for b in b9] == [8, 1]
    assert [b["start_idx"] for b in b9] == [1, 9]

    # 30 questions -> 4 batches: 8, 8, 8, 6
    b30 = split_request_into_batches(30, {"MCQ": 30}, ["MCQ"])
    assert len(b30) == 4
    assert [b["count"] for b in b30] == [8, 8, 8, 6]
    assert [b["start_idx"] for b in b30] == [1, 9, 17, 25]

    # 50 questions -> 7 batches: 8, 8, 8, 8, 8, 8, 2
    b50 = split_request_into_batches(50, {"MCQ": 50}, ["MCQ"])
    assert len(b50) == 7
    assert [b["count"] for b in b50] == [8, 8, 8, 8, 8, 8, 2]
    assert [b["start_idx"] for b in b50] == [1, 9, 17, 25, 33, 41, 49]
    # Check final partial batch
    assert b50[-1]["count"] == 2

    # 51 questions -> rejected (returns empty batch plan)
    b51 = split_request_into_batches(51, {"MCQ": 51}, ["MCQ"])
    assert b51 == []


def test_phase_2b_batch_planning_50_questions_distribution():
    """Verify type distribution is preserved across 7 batches for 50 mixed questions."""
    b50 = split_request_into_batches(
        50,
        {"MCQ": 25, "True/False": 25},
        ["MCQ", "True/False"],
    )
    assert len(b50) == 7
    assert sum(b["count"] for b in b50) == 50
    total_mcqs = sum(b["type_counts"].get("MCQ", 0) for b in b50)
    total_tf = sum(b["type_counts"].get("True/False", 0) for b in b50)
    assert total_mcqs == 25
    assert total_tf == 25
    # Final batch has 2 questions: 1 MCQ and 1 True/False
    assert b50[-1]["count"] == 2
    assert b50[-1]["type_counts"] == {"MCQ": 1, "True/False": 1}


def test_phase_2b_batched_generation_1_question():
    """generate_quiz_local_batched generates 1 question correctly."""
    def fake_local(**kwargs):
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(1)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=1,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 1},
        )
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 1
    assert quiz["questions"][0]["question_id"] == "Q1"


def test_phase_2b_batched_generation_8_questions():
    """generate_quiz_local_batched generates single-batch 8 questions."""
    calls = []
    def fake_local(**kwargs):
        cnt = kwargs["target_count"]
        calls.append(cnt)
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(i + 1) for i in range(cnt)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=8,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 8},
        )
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 8
    assert calls == [8]
    assert [q["question_id"] for q in quiz["questions"]] == [f"Q{i}" for i in range(1, 9)]


def test_phase_2b_batched_generation_9_questions_boundary():
    """generate_quiz_local_batched handles the 9-question boundary with 2 batches (8 + 1)."""
    calls = []
    def fake_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        calls.append(cnt)
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(start + i) for i in range(cnt)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=9,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 9},
        )
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 9
    assert calls == [8, 1]
    assert [q["question_id"] for q in quiz["questions"]] == [f"Q{i}" for i in range(1, 10)]


def test_phase_2b_batched_generation_30_questions():
    """generate_quiz_local_batched generates 30 questions across 4 batches (8, 8, 8, 6)."""
    calls = []
    def fake_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        calls.append(cnt)
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(start + i) for i in range(cnt)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=30,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 30},
        )
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 30
    assert calls == [8, 8, 8, 6]
    assert [q["question_id"] for q in quiz["questions"]] == [f"Q{i}" for i in range(1, 31)]


def test_phase_2b_batched_generation_50_questions_and_sequential_numbering():
    """generate_quiz_local_batched scales to 50 questions across 7 batches with contiguous IDs."""
    calls = []
    def fake_local(**kwargs):
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        calls.append(cnt)
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(start + i) for i in range(cnt)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=50,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 50},
        )
    assert quiz is not None
    assert err is None
    assert len(quiz["questions"]) == 50
    assert calls == [8, 8, 8, 8, 8, 8, 2]
    # Check final partial batch handled
    assert calls[-1] == 2
    # Check strict contiguous sequence Q1 through Q50
    expected_ids = [f"Q{i}" for i in range(1, 51)]
    assert [q["question_id"] for q in quiz["questions"]] == expected_ids


def test_phase_2b_batched_generation_51_questions_rejected():
    """generate_quiz_local_batched rejects 51 questions with a clear error message."""
    quiz, err = generate_quiz_local_batched(
        pdf_context="Context",
        target_count=51,
        target_topic="AI",
        target_diff="Medium",
        target_types=["MCQ"],
        type_counts={"MCQ": 51},
    )
    assert quiz is None
    assert err is not None
    assert "LOCAL_REQUEST_TOO_LARGE" in err
    assert "51" in err
    assert "50" in err


def test_phase_2b_multi_batch_partial_failures_30_questions():
    """Partial question failures across multiple batches are safely aggregated without losing valid questions."""
    call_idx = 0
    def fake_local(**kwargs):
        nonlocal call_idx
        call_idx += 1
        cnt = kwargs["target_count"]
        start = kwargs.get("start_idx", 1)
        if call_idx in (1, 2):
            # Batches 1 and 2: full success (8 each)
            return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(start + i) for i in range(cnt)]}, None
        elif call_idx == 3:
            # Batch 3 (8 requested): returns 6 questions (2 failed)
            qs = [_make_mock_question(start + i) for i in range(6)]
            return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": qs}, "Partial generation: Produced 6 of 8 requested questions."
        else:
            # Batch 4 (6 requested): returns 4 questions (2 failed)
            qs = [_make_mock_question(start + i) for i in range(4)]
            return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": qs}, "Partial generation: Produced 4 of 6 requested questions."

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=30,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 30},
        )

    # Total valid questions: 8 + 8 + 6 + 4 = 26 (>= 50% threshold of 15)
    assert quiz is not None
    assert len(quiz["questions"]) == 26
    # Renumbered strictly Q1 to Q26
    expected_ids = [f"Q{i}" for i in range(1, 27)]
    assert [q["question_id"] for q in quiz["questions"]] == expected_ids
    assert err is not None
    assert "Partial generation: Produced 26 of 30 requested questions" in err


def test_phase_2b_progress_callback_50_questions():
    """Progress callback reports all 7 batch transitions when generating 50 questions."""
    progress_records = []
    def on_progress(batch_num, total_batches, msg):
        progress_records.append((batch_num, total_batches, msg))

    def fake_local(**kwargs):
        cnt = kwargs["target_count"]
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(i + 1) for i in range(cnt)]}, None

    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        quiz, err = generate_quiz_local_batched(
            pdf_context="Context",
            target_count=50,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 50},
            progress_callback=on_progress,
        )

    assert quiz is not None
    assert len(progress_records) == 7
    for idx, (b_num, t_batches, msg) in enumerate(progress_records, 1):
        assert b_num == idx
        assert t_batches == 7
        assert f"Generating batch {idx} of 7" in msg


def test_phase_2b_bf16_and_nf4_forwarding():
    """load_in_4bit toggle is properly forwarded across all planned batches."""
    passed_4bit_flags = []
    def fake_local(**kwargs):
        passed_4bit_flags.append(kwargs.get("load_in_4bit"))
        cnt = kwargs["target_count"]
        return {"title": "Test", "topic": "AI", "difficulty": "Medium", "questions": [_make_mock_question(i + 1) for i in range(cnt)]}, None

    # Test NF4 mode
    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        generate_quiz_local_batched(
            pdf_context="Context",
            target_count=16,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 16},
            load_in_4bit=True,
        )
    assert passed_4bit_flags == [True, True]

    # Test default BF16 mode (load_in_4bit=None or False)
    passed_4bit_flags.clear()
    with patch("local_model_service.generate_quiz_local", side_effect=fake_local):
        generate_quiz_local_batched(
            pdf_context="Context",
            target_count=16,
            target_topic="AI",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 16},
            load_in_4bit=None,
        )
    assert passed_4bit_flags == [None, None]


def test_phase_2b_quiz_generator_validation_local_and_cloud():
    """QuizGenerator enforces 1 to 50 question limits consistently across Local, Cloud, and Demo modes."""
    dm = DatasetManager("genquiz_dataset.csv")

    # 1. Local mode - 50 questions accepted
    llm_local = LLMService(provider="local")
    gen_local = QuizGenerator(dm, llm_local)
    with patch("local_model_service.get_adapter_status", return_value={"is_available": True, "adapter_path": "/fake"}), \
         patch("local_model_service.generate_quiz_local_batched", return_value=({"title": "T", "topic": "Transformers", "difficulty": "Medium", "questions": [_make_mock_question(i + 1) for i in range(50)]}, None)):
        quiz = gen_local.generate_quiz(
            pdf_text_or_dict="Transformers attention mechanisms are foundational.",
            user_prompt="Generate 50 MCQs about Transformers.",
        )
        assert len(quiz.questions) == 50

    # 2. Local mode - 51 questions rejected
    with pytest.raises(ValueError) as exc_local:
        gen_local.generate_quiz(
            pdf_text_or_dict="Transformers attention mechanisms are foundational.",
            user_prompt="Generate 51 MCQs about Transformers.",
        )
    assert "REQUEST_TOO_LARGE" in str(exc_local.value)
    assert "51" in str(exc_local.value)
    assert "50" in str(exc_local.value)

    # 3. Cloud mode - 51 questions rejected
    llm_cloud = LLMService(api_key="fake-key", provider="groq")
    gen_cloud = QuizGenerator(dm, llm_cloud)
    with pytest.raises(ValueError) as exc_cloud:
        gen_cloud.generate_quiz(
            pdf_text_or_dict="Transformers attention mechanisms are foundational.",
            user_prompt="Generate 51 questions about Transformers.",
        )
    assert "REQUEST_TOO_LARGE" in str(exc_cloud.value)

    # 4. Demo mode - 51 questions rejected
    with pytest.raises(ValueError) as exc_demo:
        gen_local.generate_quiz(
            pdf_text_or_dict="Transformers attention mechanisms are foundational.",
            user_prompt="Generate 51 questions about Transformers.",
            force_demo=True,
        )
    assert "REQUEST_TOO_LARGE" in str(exc_demo.value)
