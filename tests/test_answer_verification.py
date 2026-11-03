"""
tests/test_answer_verification.py - Factual verification of generated questions.

Verifies:
1. Evidence matching (exact, near-verbatim, hallucinated).
2. Source checks are ADVISORY: unsupported key, better-supported distractor, hallucinated
   evidence and ungrounded explanation are recorded and lower the status but never reject.
3. Status combination, correction hints and configuration switches.
4. Batched LLM verification: agreement, disagreement, malformed output and exceptions fall back.
5. Local self-check: unavailable for non-torch models; option-order mapping; disagreement.
6. Local generation: model-check disagreement triggers bounded regeneration; advisory source
   notes are kept; duplicates are regenerated with an avoid-list; passage ids and missing
   metadata are honest.
7. Passage segmentation at inline numbered headings.
8. Cloud path: questions rejected by the model review are removed and replaced by ONE bounded
   top-up call; unavailable verification keeps questions with a lower status.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

import answer_verifier as av
import local_model_service as lms
from pdf_processor import segment_document_into_passages, split_blocks_at_numbered_headings

PASSAGE = (
    "Because the Transformer contains no recurrence and no convolution, it is inherently permutation-invariant. "
    "To give the model information about the relative or absolute order of tokens, positional encodings "
    "using sinusoidal functions of different frequencies are added to the input embeddings."
)
EVIDENCE = ("To give the model information about the relative or absolute order of tokens, positional encodings "
            "using sinusoidal functions of different frequencies are added to the input embeddings.")


def _mcq(key="B", evidence=EVIDENCE, **overrides):
    q = {
        "question": "Why are positional encodings added to the input embeddings?",
        "question_type": "MCQ",
        "options": {
            "A": "To make the model permutation-invariant",
            "B": "To give the model information about the order of tokens",
            "C": "To reduce the dimensionality of the embeddings",
            "D": "To replace the softmax function",
        },
        "correct_answer": key,
        "evidence": evidence,
        "explanation": "Positional encodings add information about token order to the input embeddings.",
    }
    q.update(overrides)
    return q


# ===========================================================================
# 1. Evidence matching
# ===========================================================================

def test_evidence_exact_and_near_verbatim_match():
    assert av.evidence_in_source(EVIDENCE, PASSAGE)
    assert av.evidence_in_source(EVIDENCE.replace("relative or absolute", "relative/absolute"), PASSAGE)


def test_hallucinated_evidence_is_not_found():
    assert not av.evidence_in_source("Positional encodings are learned weights trained jointly with attention.", PASSAGE)
    assert not av.evidence_in_source("too short", PASSAGE)


# ===========================================================================
# 2. Source checks
# ===========================================================================

def test_supported_key_passes_source_checks():
    v = av.verify_against_source(_mcq(), PASSAGE)
    assert v["status"] == "source_only" and v["reasons"] == []
    assert v["checks"]["answerable"] is True and v["checks"]["key_supported"] is True


def test_incorrect_key_with_better_supported_distractor_is_flagged():
    # Keyed answer C is unsupported; distractor B restates the evidence
    v = av.verify_against_source(_mcq(key="C"), PASSAGE)
    assert v["status"] == "unverified"
    assert "key_not_supported_by_evidence" in v["reasons"]
    assert "another_option_may_be_correct" in v["reasons"]


def test_unsupported_answer_with_hallucinated_evidence_is_flagged():
    v = av.verify_against_source(_mcq(evidence="Positional encodings are learned weights trained jointly."), PASSAGE)
    assert v["status"] == "unverified" and "evidence_not_in_source" in v["reasons"]


def test_ungrounded_explanation_is_flagged():
    v = av.verify_against_source(_mcq(explanation="Gradient clipping stabilizes recurrent optimizers."), PASSAGE)
    assert v["status"] == "unverified" and "explanation_not_grounded" in v["reasons"]


def test_source_checks_never_reject():
    for q in (_mcq(key="C"), _mcq(evidence="fabricated sentence that appears nowhere at all"), _mcq(evidence=None)):
        assert av.verify_against_source(q, PASSAGE)["status"] in ("source_only", "unverified")


def test_missing_evidence_is_unverified_not_rejected():
    v = av.verify_against_source(_mcq(evidence=None, key="C"), PASSAGE)
    assert v["status"] == "unverified" and v["reasons"] == []


def test_short_answer_support_check():
    sa = {"question": "What functions are used for positional encodings?", "question_type": "Short Answer",
          "options": None, "correct_answer": "sinusoidal functions of different frequencies",
          "evidence": EVIDENCE, "explanation": "The source says positional encodings use sinusoidal functions."}
    assert av.verify_against_source(sa, PASSAGE)["status"] == "source_only"
    bad = dict(sa, correct_answer="learned lookup tables")
    v = av.verify_against_source(bad, PASSAGE)
    assert v["status"] == "unverified" and "key_not_supported_by_evidence" in v["reasons"]


# ===========================================================================
# 3. Status, hints, configuration
# ===========================================================================

@pytest.mark.parametrize("source,model,expected", [
    ("source_only", True, "passed"), ("source_only", None, "source_only"), ("source_only", False, "rejected"),
    ("unverified", True, "model_only"), ("unverified", None, "unverified"), ("passed", True, "passed"),
    ("rejected", True, "rejected"),
])
def test_combine_status(source, model, expected):
    assert av.combine_status(source, model) == expected


def test_correction_hint_mentions_reasons():
    hint = av.correction_hint(["evidence_not_in_source", "model_check_disagrees"])
    assert "word for word" in hint and "independent check" in hint


def test_configuration_switches(monkeypatch):
    monkeypatch.delenv("QUIZ_VERIFICATION", raising=False)
    monkeypatch.delenv("QUIZ_VERIFIER", raising=False)
    assert av.verification_enabled()
    assert av.model_verifier_mode("local") == "local" and av.model_verifier_mode("groq") == "cloud"
    monkeypatch.setenv("QUIZ_VERIFIER", "off")
    assert av.model_verifier_mode("groq") == "off"
    monkeypatch.setenv("QUIZ_VERIFIER", "nonsense")
    assert av.model_verifier_mode("local") == "local"
    monkeypatch.setenv("QUIZ_VERIFICATION", "0")
    assert not av.verification_enabled()
    assert lms._source_verify(_mcq(evidence="fabricated words nowhere"), PASSAGE)["status"] is None


# ===========================================================================
# 4. Batched LLM verification
# ===========================================================================

def _items(n=2):
    return [{"id": str(i), "source": PASSAGE, "question": f"Q{i}?", "question_type": "MCQ",
             "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "correct_answer": "B", "explanation": "e"}
            for i in range(n)]


def test_llm_verify_batch_agree_and_disagree():
    llm = MagicMock()
    llm.generate_json.return_value = ({"verifications": [
        {"id": "0", "answerable": True, "key_supported": True, "other_correct_option": False,
         "explanation_consistent": True, "correct_answer": "B"},
        {"id": "1", "answerable": True, "key_supported": False, "other_correct_option": True,
         "explanation_consistent": True, "correct_answer": "A"},
    ]}, None)
    v = av.llm_verify_batch(llm, _items())
    assert v[0] == {"agrees": True, "reasons": []}
    assert v[1]["agrees"] is False
    assert {"key_not_supported", "another_option_may_be_correct", "model_check_disagrees"} <= set(v[1]["reasons"])
    assert llm.generate_json.call_count == 1


def test_llm_verify_batch_shared_source_sent_once():
    llm = MagicMock()
    llm.generate_json.return_value = ({"verifications": []}, None)
    av.llm_verify_batch(llm, _items(3), shared_source=PASSAGE)
    prompt = llm.generate_json.call_args.kwargs["user_prompt"]
    assert prompt.count(PASSAGE) == 1


@pytest.mark.parametrize("ret", [({"questions": []}, None), (None, "API down"), ("not a dict", None)])
def test_llm_verify_batch_falls_back_on_bad_output(ret):
    llm = MagicMock()
    llm.generate_json.return_value = ret
    assert av.llm_verify_batch(llm, _items()) == [None, None]


def test_llm_verify_batch_never_raises():
    llm = MagicMock()
    llm.generate_json.side_effect = RuntimeError("boom")
    assert av.llm_verify_batch(llm, _items()) == [None, None]
    assert av.llm_verify_batch(None, _items()) == [None, None]


# ===========================================================================
# 5. Local self-check
# ===========================================================================

class _TinyModel(torch.nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.n_out = n_out

    def generate(self, input_ids=None, **kwargs):
        return torch.zeros((input_ids.shape[0], input_ids.shape[1] + 3), dtype=torch.long)


def _tokenizer(answers):
    tok = MagicMock()
    tok.padding_side = "right"
    tok.pad_token_id = 0
    tok.apply_chat_template.side_effect = lambda msgs, **kw: msgs[-1]["content"]
    tok.side_effect = lambda prompts, **kw: {"input_ids": torch.zeros((len(prompts), 5), dtype=torch.long),
                                             "attention_mask": torch.ones((len(prompts), 5), dtype=torch.long)}
    tok.decode.side_effect = list(answers)
    return tok


def test_self_check_unavailable_for_non_torch_models():
    assert lms.self_check_answers_batch([dict(_mcq(), passage=PASSAGE)], MagicMock(), MagicMock()) == [None]


def test_self_check_maps_reversed_option_order():
    # Key B. Original order answer "B"; reversed order (D,C,B,A) shows original B at position C.
    tok = _tokenizer(["B", "C"])
    assert lms.self_check_answers_batch([dict(_mcq(), passage=PASSAGE)], _TinyModel(2), tok) == [True]
    assert tok.padding_side == "right"


def test_self_check_detects_disagreement_and_true_false():
    tf = {"question": "Positional encodings use sinusoidal functions.", "question_type": "True/False",
          "options": None, "correct_answer": "True", "passage": PASSAGE}
    sa = {"question": "Name it.", "question_type": "Short Answer", "options": None, "correct_answer": "x", "passage": PASSAGE}
    # MCQ: original "B" ok, reversed "B" -> maps to original C -> disagrees; T/F answers "False" -> disagrees
    tok = _tokenizer(["B", "B", "False"])
    res = lms.self_check_answers_batch([dict(_mcq(), passage=PASSAGE), tf, sa], _TinyModel(3), tok)
    assert res == [False, False, None]


# ===========================================================================
# 6. Local generation integration
# ===========================================================================

def _local_mcq(n, evidence=EVIDENCE, key="B"):
    q = _mcq(key=key, evidence=evidence)
    q["question"] = f"Question {n}: why are positional encodings added to the input embeddings in this model?"
    q["topic"], q["difficulty"] = "Transformers", "Medium"
    return q


def _run_local(parallel_returns, single_returns, context=PASSAGE, count=1):
    model, tok = MagicMock(), MagicMock()
    with patch("local_model_service.load_cached_peft_model", return_value=(model, tok)), \
         patch("local_model_service.generate_questions_local_parallel", side_effect=parallel_returns), \
         patch("local_model_service.generate_single_question_local", side_effect=single_returns) as single:
        quiz, err = lms.generate_quiz_local(
            pdf_context=context, target_count=count, target_topic="Transformers", target_diff="Medium",
            target_types=["MCQ"], type_counts={"MCQ": count}, adapter_path="/fake",
        )
    return quiz, err, single


def test_hallucinated_evidence_is_kept_with_advisory_notes():
    quiz, err, single = _run_local(
        [[(_local_mcq(1, evidence="Positional encodings are learned weights trained with attention."), None)]],
        [],
    )
    assert quiz and len(quiz["questions"]) == 1 and err is None
    assert single.call_count == 0  # lexical checks never trigger regeneration
    q = quiz["questions"][0]
    assert q["verification_status"] == "unverified"
    assert "evidence_not_in_source" in q["verification_notes"]
    assert q["source_passage_id"] == "P1"


def test_supported_question_gets_source_status():
    quiz, err, single = _run_local([[(_local_mcq(1), None)]], [])
    q = quiz["questions"][0]
    assert q["verification_status"] == "source_only" and q["verification_notes"] == []
    assert q["evidence"] == EVIDENCE


def test_model_check_regeneration_is_bounded():
    with patch("local_model_service.self_check_answers_batch", return_value=[False]):
        quiz, err, single = _run_local([[(_local_mcq(1), None)]], [(_local_mcq(n), None) for n in range(2, 9)])
    assert quiz is None and "model_check_disagrees" in err
    assert single.call_count == lms.LOCAL_MAX_RETRIES


def test_model_check_disagreement_triggers_regeneration():
    with patch("local_model_service.self_check_answers_batch", side_effect=[[False], [True]]):
        quiz, err, single = _run_local([[(_local_mcq(1), None)]], [(_local_mcq(2), None)])
    assert quiz and quiz["questions"][0]["verification_status"] == "passed"
    assert "independent check" in single.call_args.kwargs["correction"]


def test_duplicate_is_regenerated_with_avoid_list():
    dup = _local_mcq(1)
    fresh = _mcq()
    fresh.update(question="What do the sinusoidal functions of different frequencies encode in the Transformer?",
                 topic="Transformers", difficulty="Medium")
    quiz, err, single = _run_local([[(dup, None), (dict(dup), None)]], [(fresh, None)], count=2)
    assert quiz and len(quiz["questions"]) == 2
    avoid = single.call_args.kwargs["avoid_questions"]
    assert avoid and dup["question"] in avoid


def test_missing_source_metadata_is_not_invented():
    quiz, err, _ = _run_local([[(_local_mcq(1), None)]], [])
    q = quiz["questions"][0]
    assert q["source_page"] is None
    assert q["source_section"] == "General"
    assert q["source_passage_id"] == "P1"


def test_verification_disabled_keeps_previous_behaviour(monkeypatch):
    monkeypatch.setenv("QUIZ_VERIFICATION", "0")
    quiz, err, single = _run_local([[(_local_mcq(1, key="C"), None)]], [])
    assert quiz and single.call_count == 0
    assert "verification_status" not in quiz["questions"][0]


# ===========================================================================
# 7. Segmentation
# ===========================================================================

def test_inline_numbered_headings_split_passages():
    page = ("Overview\n1. Introduction\nThe model is described here in a full sentence for context.\n"
            "2. Attention Mechanism\nAttention weights are computed from queries and keys.\n"
            "3. The model uses residual connections.")
    blocks = split_blocks_at_numbered_headings(page)
    assert len(blocks) == 3 and blocks[1].startswith("1. Introduction") and blocks[2].startswith("2. Attention Mechanism")
    assert "3. The model uses residual connections." in blocks[2]  # sentence, not a heading


def test_segmentation_preserves_page_and_section_metadata():
    pages = [{"page": 1, "text": "1. Introduction\n" + "Transformers process sequences in parallel. " * 5 +
              "\n2. Positional Encoding\n" + "Positional encodings add order information. " * 5}]
    passages = segment_document_into_passages(pages, has_page_numbers=True)
    assert [p["section"] for p in passages] == ["1. Introduction", "2. Positional Encoding"]
    assert all(p["page"] == 1 for p in passages)


# ===========================================================================
# 8. Cloud path
# ===========================================================================

CLOUD_CONTEXT = "Transformers overview. " + PASSAGE


def _cloud_q(qid, evidence, key="B"):
    q = _mcq(key=key, evidence=evidence)
    q.update(question_id=qid, question=f"{qid}: why are positional encodings added in the Transformer architecture?",
             topic="Transformers", difficulty="Medium", source_page=None, source_section=None)
    return q


def _cloud_generator(first_questions, topup_questions, verify_answer):
    from dataset import DatasetManager
    from llm_service import LLMService
    from quiz_generator import QuizGenerator

    calls = {"generate": 0, "verify": 0}

    def fake_generate_json(system_prompt, user_prompt, temperature=0.2, max_tokens=3000):
        if "strict exam reviewer" in system_prompt:
            calls["verify"] += 1
            return verify_answer(user_prompt)
        calls["generate"] += 1
        qs = first_questions if calls["generate"] == 1 else topup_questions
        return {"title": "T", "topic": "Transformers", "difficulty": "Medium", "questions": qs}, None

    llm = LLMService(api_key="fake-key", provider="groq")
    llm.generate_json = fake_generate_json
    return QuizGenerator(DatasetManager("genquiz_dataset.csv"), llm), calls


def _agree_all(prompt):
    import re
    ids = re.findall(r"--- ITEM (\d+) ---", prompt)
    return {"verifications": [{"id": i, "answerable": True, "key_supported": True, "other_correct_option": False,
                               "explanation_consistent": True, "correct_answer": "B"} for i in ids]}, None


def _review_key_b(prompt):
    """Reviewer that keys B for every item, so any item keyed otherwise is rejected."""
    import re
    ids = re.findall(r"--- ITEM (\d+) ---", prompt)
    return {"verifications": [{"id": i, "answerable": True, "key_supported": True, "other_correct_option": False,
                               "explanation_consistent": True, "correct_answer": "B"} for i in ids]}, None


def test_cloud_rejected_question_replaced_by_single_top_up():
    gen, calls = _cloud_generator(
        [_cloud_q("Q1", EVIDENCE),
         _cloud_q("Q2", EVIDENCE, key="C") | {
             "question": "What property does the Transformer have because it lacks recurrence and convolution?"}],
        [_cloud_q("Q9", EVIDENCE) | {"question": "Which functions are used to build positional encodings in the model?"}],
        _review_key_b,
    )
    quiz = gen.generate_quiz(CLOUD_CONTEXT, "Generate 2 MCQ questions about Transformers. Use medium difficulty.")
    assert len(quiz.questions) == 2
    assert [q.correct_answer for q in quiz.questions] == ["B", "B"]
    assert all(q.verification_status == "passed" for q in quiz.questions)
    assert calls == {"generate": 2, "verify": 2}  # bounded: one top-up and its verification
    assert any("Answer Verification" in n and "rejected" in n for n in quiz.validation_notes)


def test_cloud_verification_unavailable_keeps_questions():
    gen, calls = _cloud_generator([_cloud_q("Q1", EVIDENCE)], [], lambda p: (None, "rate limited"))
    quiz = gen.generate_quiz(CLOUD_CONTEXT, "Generate 1 MCQ question about Transformers. Use medium difficulty.")
    assert len(quiz.questions) == 1 and quiz.questions[0].verification_status == "source_only"
    assert calls["generate"] == 1


def test_cloud_model_disagreement_rejects_question():
    def disagree(prompt):
        import re
        return {"verifications": [{"id": i, "answerable": True, "key_supported": True,
                                   "other_correct_option": False, "explanation_consistent": True,
                                   "correct_answer": "A"} for i in re.findall(r"--- ITEM (\d+) ---", prompt)]}, None
    gen, calls = _cloud_generator([_cloud_q("Q1", EVIDENCE), _cloud_q("Q2", EVIDENCE) | {
        "question": "Which functions are used to build positional encodings in the model?"}], [], disagree)
    with pytest.raises(ValueError):
        # every question rejected and the single top-up returns nothing -> no valid questions
        gen.generate_quiz(CLOUD_CONTEXT, "Generate 2 MCQ questions about Transformers. Use medium difficulty.")
    assert calls["generate"] == 2  # still bounded to one top-up


def test_local_provider_cloud_verifier_requires_opt_in(monkeypatch):
    from dataset import DatasetManager
    from llm_service import LLMService
    from quiz_generator import QuizGenerator

    gen = QuizGenerator(DatasetManager("genquiz_dataset.csv"), LLMService(provider="local"))
    monkeypatch.delenv("QUIZ_VERIFIER", raising=False)
    assert gen._model_checker() is None
    monkeypatch.setenv("QUIZ_VERIFIER", "cloud")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with patch("quiz_generator.LLMService.has_active_credentials", return_value=False):
        assert gen._model_checker() is None
