"""
tests/test_fast_inference.py - Unit tests for accelerated local inference and synchronization.

Verifies:
1. Batched output ordering (questions maintain correct index and alignment).
2. Type-aware max_new_tokens limits (MCQ, True/False, Short Answer).
3. Qwen EOS termination tokens (<|im_end|> and eos_token_id).
4. Partial batch failure triggering sequential fallback retry.
5. Sequential retry recovery and graceful partial delivery.
6. Inference mode and KV-caching (use_cache=True).
7. Question count synchronization between active quiz, conversational intents, and UI state.
"""

from unittest.mock import MagicMock, patch
import pytest
import torch

from local_model_service import (
    PARALLEL_MICRO_BATCH_SIZE,
    TYPE_MAX_NEW_TOKENS,
    get_type_max_new_tokens,
    generate_questions_local_parallel,
    generate_single_question_local,
    generate_quiz_local,
)
from conversational_agent import handle_conversational_turn, get_initial_conversation_state
from quiz_generator import GeneratedQuiz, GeneratedQuestion


# ===========================================================================
# 1. Type-aware max_new_tokens tests
# ===========================================================================

def test_type_aware_max_new_tokens_limits():
    """Verify calibrated max_new_tokens per question type."""
    assert TYPE_MAX_NEW_TOKENS["MCQ"] == 240
    assert TYPE_MAX_NEW_TOKENS["True/False"] == 160
    assert TYPE_MAX_NEW_TOKENS["Short Answer"] == 180

    assert get_type_max_new_tokens("MCQ") == 240
    assert get_type_max_new_tokens("True/False") == 160
    assert get_type_max_new_tokens("Short Answer") == 180
    assert get_type_max_new_tokens("UnknownType") == 220

    # Custom limit lower bound is respected
    assert get_type_max_new_tokens("MCQ", custom_limit=100) == 100
    # Custom limit higher than default does not expand beyond type calibration
    assert get_type_max_new_tokens("MCQ", custom_limit=500) == 240


# ===========================================================================
# 2. Batched Output Ordering Tests
# ===========================================================================

def test_batched_output_ordering():
    """Verify that batched inference maintains strict index ordering."""
    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([])
    mock_tokenizer = MagicMock()

    mock_tokenizer.padding_side = "right"
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token_id = 2
    mock_tokenizer.convert_tokens_to_ids.return_value = 151645

    def fake_apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
        return f"PROMPT_{messages[1]['content'][:20]}"

    mock_tokenizer.apply_chat_template.side_effect = fake_apply_chat_template

    def fake_tokenizer_call(prompts, **kwargs):
        batch_size = len(prompts)
        return {
            "input_ids": torch.zeros((batch_size, 10), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, 10), dtype=torch.long),
        }

    mock_tokenizer.side_effect = fake_tokenizer_call

    # Mock model generation returning 4 distinct outputs
    # output length = input length (10) + generated tokens (5)
    mock_outputs = torch.zeros((4, 15), dtype=torch.long)
    mock_model.generate.return_value = mock_outputs

    # Mock tokenizer decode to return specific question JSON for each batch index
    decode_responses = [
        '{"question": "Question A?", "question_type": "MCQ", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "correct_answer": "A", "explanation": "Exp A"}',
        '{"question": "Question B?", "question_type": "MCQ", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "correct_answer": "B", "explanation": "Exp B"}',
        '{"question": "Question C?", "question_type": "MCQ", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "correct_answer": "C", "explanation": "Exp C"}',
        '{"question": "Question D?", "question_type": "MCQ", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "correct_answer": "D", "explanation": "Exp D"}',
    ]
    mock_tokenizer.decode.side_effect = decode_responses

    specs = [
        {"context": "Context 1", "topic": "AI", "qtype": "MCQ", "difficulty": "Medium", "bloom_level": "Remembering"},
        {"context": "Context 2", "topic": "AI", "qtype": "MCQ", "difficulty": "Medium", "bloom_level": "Remembering"},
        {"context": "Context 3", "topic": "AI", "qtype": "MCQ", "difficulty": "Medium", "bloom_level": "Remembering"},
        {"context": "Context 4", "topic": "AI", "qtype": "MCQ", "difficulty": "Medium", "bloom_level": "Remembering"},
    ]

    results = generate_questions_local_parallel(specs, mock_model, mock_tokenizer)

    assert len(results) == 4
    for idx, (res_json, err) in enumerate(results):
        assert err is None
        assert res_json is not None
        expected_letter = chr(ord('A') + idx)
        assert res_json["question"] == f"Question {expected_letter}?"
        assert res_json["correct_answer"] == expected_letter

    # Verify padding_side was restored
    assert mock_tokenizer.padding_side == "right"


# ===========================================================================
# 3. EOS and Chat Template Termination Tokens
# ===========================================================================

def test_eos_termination_and_kv_cache_in_generation():
    """Verify model.generate receives correct eos_ids and use_cache=True."""
    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([])
    mock_tokenizer = MagicMock()

    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token_id = 151643
    mock_tokenizer.convert_tokens_to_ids.return_value = 151645  # <|im_end|>
    mock_tokenizer.apply_chat_template.return_value = "Mock formatted prompt"
    mock_tokenizer.return_value = {
        "input_ids": torch.zeros((1, 10), dtype=torch.long),
        "attention_mask": torch.ones((1, 10), dtype=torch.long),
    }

    mock_model.generate.return_value = torch.zeros((1, 20), dtype=torch.long)
    mock_tokenizer.decode.return_value = (
        '{"question": "Is AI cool?", "question_type": "True/False", "correct_answer": "True", "explanation": "Because it is."}'
    )

    res, err = generate_single_question_local(
        context="Transformers and deep learning.",
        topic="AI",
        qtype="True/False",
        difficulty="Easy",
        bloom_level="Remember",
        model=mock_model,
        tokenizer=mock_tokenizer,
    )

    assert err is None
    assert res is not None
    assert mock_model.generate.called
    kwargs = mock_model.generate.call_args[1]
    assert kwargs.get("use_cache") is True
    assert 151645 in kwargs.get("eos_token_id")
    assert kwargs.get("max_new_tokens") == 160  # Type-aware for True/False


# ===========================================================================
# 4. Partial Batch Failure & Sequential Retry Fallback
# ===========================================================================

def _make_valid_mcq(idx: int, topic: str = "Attention"):
    return {
        "question": f"Question {idx} regarding transformer attention mechanisms and self-attention?",
        "question_type": "MCQ",
        "options": {
            "A": f"Distinct specific choice Alpha {idx}",
            "B": f"Distinct specific choice Beta {idx}",
            "C": f"Distinct specific choice Gamma {idx}",
            "D": f"Distinct specific choice Delta {idx}",
        },
        "correct_answer": "A",
        "explanation": f"Detailed educational explanation for question {idx}.",
        "topic": topic,
        "difficulty": "Medium",
        "bloom_level": "Analyze",
    }


def test_partial_batch_failure_recovers_via_sequential_retry():
    """
    In a 4-question micro-batch:
    Questions 1, 3, 4 succeed in parallel.
    Question 2 produces invalid output in parallel, but succeeds on sequential retry.
    Final output must contain all 4 valid questions.
    """
    passages = "\n\n".join([f"Passage {i} detailed background text on attention mechanism." for i in range(1, 5)])

    parallel_return = [
        (_make_valid_mcq(1), None),
        (None, "LOCAL_INVALID_JSON: Extra data"),
        (_make_valid_mcq(3), None),
        (_make_valid_mcq(4), None),
    ]

    retry_return = (_make_valid_mcq(2), None)

    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([])
    mock_tokenizer = MagicMock()

    with patch("local_model_service.load_cached_peft_model", return_value=(mock_model, mock_tokenizer)), \
         patch("local_model_service.generate_questions_local_parallel", return_value=parallel_return), \
         patch("local_model_service.generate_single_question_local", return_value=retry_return) as mock_retry:

        quiz_dict, err = generate_quiz_local(
            pdf_context=passages,
            target_count=4,
            target_topic="Attention",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 4},
            adapter_path="/fake",
        )

        assert quiz_dict is not None
        assert len(quiz_dict["questions"]) == 4
        assert mock_retry.call_count == 1
        assert err is None


def test_partial_batch_failure_unrecoverable_preserves_valid_questions():
    """
    If sequential retry also fails for Question 2, remaining 3 valid questions
    are preserved and renumbered Q1, Q2, Q3 (exceeding 50% min success ratio).
    """
    passages = "\n\n".join([f"Passage {i} detailed background text on attention mechanism." for i in range(1, 5)])

    parallel_return = [
        (_make_valid_mcq(1), None),
        (None, "LOCAL_INVALID_JSON: Extra data"),
        (_make_valid_mcq(3), None),
        (_make_valid_mcq(4), None),
    ]

    # Retry also fails
    retry_return = (None, "LOCAL_INVALID_JSON: Extra data on retry")

    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([])
    mock_tokenizer = MagicMock()

    with patch("local_model_service.load_cached_peft_model", return_value=(mock_model, mock_tokenizer)), \
         patch("local_model_service.generate_questions_local_parallel", return_value=parallel_return), \
         patch("local_model_service.generate_single_question_local", return_value=retry_return):

        quiz_dict, err = generate_quiz_local(
            pdf_context=passages,
            target_count=4,
            target_topic="Attention",
            target_diff="Medium",
            target_types=["MCQ"],
            type_counts={"MCQ": 4},
            adapter_path="/fake",
        )

        assert quiz_dict is not None
        assert len(quiz_dict["questions"]) == 3
        assert [q["question_id"] for q in quiz_dict["questions"]] == ["Q1", "Q2", "Q3"]
        assert err is not None
        assert "Partial generation: Produced 3 of 4 requested questions" in err


# ===========================================================================
# 5. Question Count Synchronization Tests
# ===========================================================================

def test_conversational_sync_preserves_active_quiz_count():
    """
    Verify that conversational modifications to an active 30-question quiz
    preserve target_count=30 across CHANGE_DIFFICULTY, CHANGE_TYPES, FOCUS_TOPIC, and CREATE_QUIZ.
    """
    gen_questions = []
    for i in range(1, 31):
        raw = _make_valid_mcq(i)
        gen_questions.append(
            GeneratedQuestion(
                question_id=f"Q{i}",
                question=raw["question"],
                question_type=raw["question_type"],
                options=raw["options"],
                correct_answer=raw["correct_answer"],
                explanation=raw["explanation"],
                topic=raw["topic"],
                difficulty=raw["difficulty"],
            )
        )

    active_quiz = GeneratedQuiz(
        title="30-Question Attention Assessment",
        topic="Attention Mechanisms",
        difficulty="Medium",
        questions=gen_questions,
        source_grounding="Grounding verification confirmed.",
    )

    pdf_dict = {
        "is_valid": True,
        "text": "Detailed attention mechanism text for testing.",
        "num_pages": 5,
        "toc": [],
        "sections": [{"title": "Chapter 2: Multi-Head Attention", "page": 2, "text": "Self-attention mechanism."}],
        "passages": [{"text": "Self-attention mechanism details.", "page": 2, "section": "Chapter 2"}],
    }

    mock_generator = MagicMock()
    mock_generator.generate_quiz.return_value = active_quiz

    # 1. CHANGE_DIFFICULTY
    conv_state_diff = get_initial_conversation_state()
    msg, res_quiz = handle_conversational_turn(
        user_message="Make the questions harder",
        conv_state=conv_state_diff,
        generator=mock_generator,
        pdf_data=pdf_dict,
        current_quiz=active_quiz,
    )
    assert conv_state_diff["target_count"] == 30
    assert conv_state_diff["current_difficulty"] == "Hard"
    # Verify the generator received prompt with 30 questions
    call_prompt = mock_generator.generate_quiz.call_args[1]["user_prompt"]
    assert "Generate 30" in call_prompt

    # 2. CHANGE_TYPES
    conv_state_types = get_initial_conversation_state()
    msg, res_quiz = handle_conversational_turn(
        user_message="Change all questions to True/False",
        conv_state=conv_state_types,
        generator=mock_generator,
        pdf_data=pdf_dict,
        current_quiz=active_quiz,
    )
    assert conv_state_types["target_count"] == 30
    assert conv_state_types["current_types"] == ["True/False"]
    call_prompt = mock_generator.generate_quiz.call_args[1]["user_prompt"]
    assert "Generate 30" in call_prompt

    # 3. FOCUS_TOPIC
    conv_state_topic = get_initial_conversation_state()
    msg, res_quiz = handle_conversational_turn(
        user_message="Focus on multi-head attention",
        conv_state=conv_state_topic,
        generator=mock_generator,
        pdf_data=pdf_dict,
        current_quiz=active_quiz,
    )
    assert conv_state_topic["target_count"] == 30
    call_prompt = mock_generator.generate_quiz.call_args[1]["user_prompt"]
    assert "Generate 30" in call_prompt

    # 4. CREATE_QUIZ without explicit count when active quiz is 30 questions
    conv_state_create = get_initial_conversation_state()
    msg, res_quiz = handle_conversational_turn(
        user_message="Generate a new quiz on transformer encoders",
        conv_state=conv_state_create,
        generator=mock_generator,
        pdf_data=pdf_dict,
        current_quiz=active_quiz,
    )
    assert conv_state_create["target_count"] == 30
    call_prompt = mock_generator.generate_quiz.call_args[1]["user_prompt"]
    assert "Generate 30" in call_prompt
