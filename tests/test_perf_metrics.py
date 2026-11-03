"""
tests/test_perf_metrics.py - Unit tests for per-stage performance instrumentation.

Verifies:
1. Helpers are strict no-ops when no recorder is active.
2. record_generation() collects stages, counters, totals and error status.
3. Retry scope prefixes stage names without double counting.
4. The generate() timing observer returns scores unchanged and splits prefill/decode.
5. Instrumentation does not alter model.generate() settings, and only adds the
   observer while recording.
6. Retry/batch counters and failure labels from generate_quiz_local().
7. Reports never contain document text or prompts.
8. QuizGenerator.generate_quiz() publishes a report (demo path).
"""

import json
from unittest.mock import MagicMock, patch

import pytest
import torch

import perf_metrics
from local_model_service import (
    _failure_label,
    generate_quiz_local,
    generate_single_question_local,
)


def _stage(report, name):
    return next((s for s in report["stages"] if s["stage"] == name), None)


# ===========================================================================
# 1-3. Recorder core
# ===========================================================================

def test_helpers_are_noops_without_active_recorder():
    assert perf_metrics.current() is None
    with perf_metrics.stage("decode"):
        pass
    perf_metrics.incr("retry_attempts")
    perf_metrics.set_meta(provider="x")
    perf_metrics.push_scope("retry")
    perf_metrics.pop_scope()
    assert perf_metrics.generation_timer() is None
    assert perf_metrics.current() is None


def test_record_generation_collects_stages_counters_and_total():
    with perf_metrics.record_generation(provider="local", model="m") as rec:
        perf_metrics.add_time("tokenization", 0.25)
        perf_metrics.add_time("tokenization", 0.25)
        perf_metrics.incr("retry_attempts", 2)
        with perf_metrics.scope("retry"):
            perf_metrics.add_time("decode", 1.0)
        perf_metrics.add_wall("retry_wall_s", 1.5)

    report = perf_metrics.last_report()
    assert report is not None
    assert report["meta"]["provider"] == "local"
    assert report["meta"]["status"] == "success"
    tok = _stage(report, "tokenization")
    assert tok["seconds"] == pytest.approx(0.5) and tok["calls"] == 2
    assert _stage(report, "retry.decode")["seconds"] == pytest.approx(1.0)
    assert _stage(report, "decode") is None
    assert report["counters"]["retry_attempts"] == 2
    assert report["wall"]["retry_wall_s"] == pytest.approx(1.5)
    assert report["measured_s"] == pytest.approx(1.5)
    assert report["total_s"] >= 0.0
    assert perf_metrics.current() is None


def test_record_generation_reports_error_status_and_reraises():
    with pytest.raises(ValueError):
        with perf_metrics.record_generation(provider="groq"):
            raise ValueError("boom")
    report = perf_metrics.last_report()
    assert report["meta"]["status"] == "error"
    assert report["meta"]["error_type"] == "ValueError"
    assert perf_metrics.current() is None


# ===========================================================================
# 4. Generation timing observer
# ===========================================================================

def test_generation_timer_returns_scores_unchanged_and_splits_time():
    with perf_metrics.record_generation():
        timer = perf_metrics.generation_timer()
        scores = torch.randn(2, 10)
        for _ in range(5):
            out = timer(torch.zeros(2, 3, dtype=torch.long), scores)
            assert out is scores
        perf_metrics.finish_generation_timer(timer, batch_size=2)

    report = perf_metrics.last_report()
    assert _stage(report, "prefill")["calls"] == 1
    assert _stage(report, "decode")["calls"] == 1
    assert report["counters"]["decode_steps"] == 5
    assert report["counters"]["sequences"] == 2
    assert report["counters"]["generate_calls"] == 1


# ===========================================================================
# 5. Generation settings unchanged
# ===========================================================================

def _mock_model_and_tokenizer():
    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([])
    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token_id = 151643
    mock_tokenizer.convert_tokens_to_ids.return_value = 151645
    mock_tokenizer.apply_chat_template.return_value = "Mock formatted prompt"
    mock_tokenizer.return_value = {
        "input_ids": torch.zeros((1, 10), dtype=torch.long),
        "attention_mask": torch.ones((1, 10), dtype=torch.long),
    }
    mock_model.generate.return_value = torch.zeros((1, 20), dtype=torch.long)
    mock_tokenizer.decode.return_value = (
        '{"question": "Is AI cool today?", "question_type": "True/False", '
        '"correct_answer": "True", "explanation": "Because it is."}'
    )
    return mock_model, mock_tokenizer


def _call_single(model, tokenizer):
    return generate_single_question_local(
        context="Transformers and deep learning.",
        topic="AI",
        qtype="True/False",
        difficulty="Easy",
        bloom_level="Remember",
        model=model,
        tokenizer=tokenizer,
    )


def test_instrumentation_preserves_generate_settings():
    model_a, tok_a = _mock_model_and_tokenizer()
    res_plain, err_plain = _call_single(model_a, tok_a)
    plain_kwargs = model_a.generate.call_args[1]
    assert "logits_processor" not in plain_kwargs

    model_b, tok_b = _mock_model_and_tokenizer()
    with perf_metrics.record_generation(provider="local"):
        res_rec, err_rec = _call_single(model_b, tok_b)
    rec_kwargs = dict(model_b.generate.call_args[1])
    observer = rec_kwargs.pop("logits_processor")

    assert len(observer) == 1 and isinstance(observer[0], perf_metrics.GenerationTimer)
    assert set(rec_kwargs) == set(plain_kwargs)
    for key in ("max_new_tokens", "temperature", "do_sample", "pad_token_id", "eos_token_id", "use_cache"):
        assert rec_kwargs[key] == plain_kwargs[key]
    assert res_rec == res_plain and err_rec == err_plain

    report = perf_metrics.last_report()
    for name in ("prompt_construction", "tokenization", "prefill", "decode", "parsing"):
        assert _stage(report, name) is not None, name


# ===========================================================================
# 6-7. Retry / batch counters, privacy
# ===========================================================================

def _make_valid_mcq(idx: int):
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
        "topic": "Attention",
        "difficulty": "Medium",
    }


def test_generate_quiz_local_records_retry_and_batch_counters_without_text():
    secret_marker = "ZZPRIVATEDOCUMENTTEXTZZ"
    passages = "\n\n".join(
        [f"Passage {i} {secret_marker} detailed background text on attention mechanism." for i in range(1, 6)]
    )
    parallel_return = [
        (_make_valid_mcq(1), None),
        (None, "LOCAL_INVALID_JSON: Extra data"),
        (_make_valid_mcq(3), None),
        (_make_valid_mcq(4), None),
    ]
    retry_returns = [(None, "LOCAL_NO_JSON: nothing"), (_make_valid_mcq(2), None)]

    mock_model, mock_tokenizer = MagicMock(), MagicMock()
    with perf_metrics.record_generation(provider="local"):
        with patch("local_model_service.load_cached_peft_model", return_value=(mock_model, mock_tokenizer)), \
             patch("local_model_service.generate_questions_local_parallel",
                   side_effect=[parallel_return, [(_make_valid_mcq(5), None)]]), \
             patch("local_model_service.generate_single_question_local", side_effect=retry_returns):
            quiz_dict, err = generate_quiz_local(
                pdf_context=passages,
                target_count=5,
                target_topic="Attention",
                target_diff="Medium",
                target_types=["MCQ"],
                type_counts={"MCQ": 5},
                adapter_path="/fake",
            )

    assert quiz_dict is not None and len(quiz_dict["questions"]) == 5 and err is None
    report = perf_metrics.last_report()
    c = report["counters"]
    assert c["parallel_micro_batches"] == 2
    assert c["questions_needing_retry"] == 1
    assert c["retry_attempts"] == 2
    assert c["retry_recovered"] == 1
    assert c["first_pass_failure.LOCAL_INVALID_JSON"] == 1
    assert c["retry_failure.LOCAL_NO_JSON"] == 1
    assert "retry_wall_s" in report["wall"]
    assert _stage(report, "model_load") is not None
    assert _stage(report, "validation") is not None
    assert secret_marker not in json.dumps(report)


def test_failure_labels_are_coarse_and_text_free():
    assert _failure_label("LOCAL_INVALID_JSON: Expecting ',' delimiter") == "LOCAL_INVALID_JSON"
    assert _failure_label("Duplicate question generated") == "duplicate"
    assert _failure_label("MCQ option B is a generic placeholder ('First')") == "placeholder"
    assert _failure_label("Ungrounded answer: Expected answer 'x y'") == "ungrounded_answer"
    assert _failure_label(None) == "other"


# ===========================================================================
# 8. QuizGenerator integration (demo path, no model)
# ===========================================================================

def test_quiz_generator_publishes_report_for_demo_generation():
    from dataset import DatasetManager
    from llm_service import LLMService
    from quiz_generator import QuizGenerator

    generator = QuizGenerator(DatasetManager("genquiz_dataset.csv"), LLMService(provider="demo"))
    quiz = generator.generate_quiz(
        pdf_text_or_dict=None,
        user_prompt="Generate 3 MCQs about Transformers. Use medium difficulty.",
        force_demo=True,
    )
    report = perf_metrics.last_report()
    assert report["meta"]["provider"] == "demo"
    assert report["meta"]["requested_count"] == 3
    assert report["meta"]["delivered_count"] == len(quiz.questions)
    assert report["meta"]["status"] == "success"
