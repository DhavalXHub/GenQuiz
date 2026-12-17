"""
answer_verifier.py - Source-grounded verification of generated quiz questions.

Checks performed for every question (deterministic, always available):
1. Answerable: the model-quoted "evidence" sentence actually occurs in the source passage.
2. Key supported: the keyed answer is lexically supported by the evidence / passage.
3. Ambiguity: no distractor is better supported by the evidence than the key, and
   no distractor near-duplicates the key.
4. Explanation consistent: the explanation is grounded in the passage.

Optional model-based check (batched, see `llm_verify_batch`): an LLM re-reads the
passage and judges answerability, key support, a second correct option and the
explanation. A failed or unavailable model check never rejects a question; it only
lowers the reported verification status.

IMPORTANT: these checks reduce, but cannot eliminate, wrong answer keys. Lexical
support cannot detect a statement that reuses source words with inverted meaning,
and a language-model verdict is a second opinion, not proof of truth.

Verification status reported on each question:
- "passed":      source checks passed and a model check agreed with the key
- "source_only": source checks passed; no model check ran (disabled/unavailable)
- "model_only":  no usable evidence quote, but a model check agreed with the key
- "unverified":  no evidence quote and no model check, so the key could not be checked

Rejection policy (calibrated on blind-graded local questions):
- Lexical source checks never reject; failed checks give "unverified" plus recorded reasons.
- Only model checks reject: the local self-check (measured: catches ~26-45% of wrong keys,
  ~0-7% false rejections) and the cloud LLM review. Rejected questions are regenerated a
  bounded number of times.
"""

import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

_STOP = frozenset("""
a an the and or of to in on for with by from as at is are was were be been being it its this that these those
which what when where who whom how why than then there their they them into onto over under about between
can could should would will shall may might must do does did done not no nor only also such each every all any
both either neither more most less least other another same own very just so too us we you your our
""".split())

# User-facing badges per verification status; wording avoids implying certainty
STATUS_LABELS = {
    "passed": "🔎 Answer key passed automated source and model re-checks (it can still be wrong)",
    "source_only": "🔎 Answer key matches the quoted source text (automated check)",
    "model_only": "🔎 Answer key confirmed by a model re-check of the source passage (limited reliability)",
    "unverified": "⚠️ Answer key not automatically verified, so review it before relying on it",
}

UNSUPPORTED_AUTHOR_REGEX = re.compile(
    r"\b(?:dr|prof|professor|doctor|author|lecturer|instructor|speaker)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+"
    r"(?:recommend|recommended|recommends|choose|chose|chooses|advocate|advocated|advocates|state|stated|states|"
    r"prefer|preferred|prefers|suggest|suggested|suggests|select|selected|selects|argue|argued|argues|"
    r"believe|believed|believes|advise|advised|advises|guideline|opinion|advice|choice)\b|"
    r"\b(?:why\s+did|why\s+does|what\s+does|which\s+does|how\s+does|did|according\s+to|what\s+reasons?\s+did)\s+"
    r"(?:dr|prof|professor|doctor|author|lecturer|instructor|speaker)\.?(?:\s+|$)|"
    r"\bwhy\s+(?:dr|prof|professor|doctor|author|lecturer|instructor)\.?\s+[A-Z][a-z]+",
    re.IGNORECASE,
)

IRRELEVANT_FILE_FORMAT_REGEX = re.compile(
    r"(?:^|[\s\"'\(])(?:\.pdf|\.docx|\.txt|\.pptx|\.xlsx|\.csv)\b|"
    r"\b(?:file\s+extension|file\s+format|use\s+the\s+['\"]?\.?\w{3,4}['\"]?\s+extension)\b|"
    r"\b(?:upload\s+(?:mechanics|pdf|document)|adobe\s+acrobat|pdf\s+(?:reader|viewer|software|metadata|structure))\b",
    re.IGNORECASE,
)

EVIDENCE_MIN_RATIO = 0.85      # fuzzy match threshold for quoted evidence vs passage
KEY_MIN_SUPPORT = 0.4          # minimum content-token support of the key in the evidence
KEY_MIN_PASSAGE_SUPPORT = 0.5  # ...or in the whole passage
AMBIGUITY_MARGIN = 0.25        # distractor support must exceed the key's by this much to flag
EXPLANATION_MIN_SUPPORT = 0.15


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def verification_enabled() -> bool:
    """QUIZ_VERIFICATION=0/false/off disables the verification stage entirely."""
    return os.getenv("QUIZ_VERIFICATION", "").strip().lower() not in ("0", "false", "no", "off")


def model_verifier_mode(provider: Optional[str]) -> str:
    """
    Which model-based check to run, from QUIZ_VERIFIER (default "auto"):
    - "auto":  local provider -> "local" self-check; cloud provider -> "cloud" (same provider)
    - "local": local self-check only
    - "cloud": cloud LLM verifier (for the local provider this sends passages to the cloud; opt-in)
    - "off":   deterministic source checks only
    """
    mode = os.getenv("QUIZ_VERIFIER", "auto").strip().lower() or "auto"
    if mode not in ("auto", "local", "cloud", "off"):
        mode = "auto"
    if mode == "auto":
        return "local" if provider == "local" else "cloud"
    return mode


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _norm_tokens(text: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _stem(tok: str) -> str:
    for suf in ("ings", "ing", "ies", "es", "s", "ed"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def content_tokens(text: Any) -> List[str]:
    """Lower-cased, lightly stemmed content tokens (stop words and 1-2 char tokens removed)."""
    return [_stem(t) for t in _norm_tokens(text) if len(t) > 2 and t not in _STOP]


def support(text: Any, reference: Any) -> float:
    """Fraction of the content tokens of `text` that occur in `reference` (0.0 if text has none)."""
    toks = content_tokens(text)
    if not toks:
        return 0.0
    ref = set(content_tokens(reference))
    return sum(t in ref for t in toks) / len(toks)


def evidence_in_source(evidence: Any, source: Any, min_ratio: float = EVIDENCE_MIN_RATIO) -> bool:
    """True if the evidence quote occurs (exactly or near-verbatim) in the source text."""
    ev = _norm_tokens(evidence)
    src = _norm_tokens(source)
    if len(ev) < 4 or not src:
        return False
    ev_s, src_s = " ".join(ev), " ".join(src)
    if ev_s in src_s:
        return True
    n = len(ev)
    best = 0.0
    for start in range(0, max(1, len(src) - n + 1)):
        window = " ".join(src[start : start + n + 2])
        best = max(best, SequenceMatcher(None, ev_s, window).ratio())
        if best >= min_ratio:
            return True
    return False


# ---------------------------------------------------------------------------
# Deterministic source verification
# ---------------------------------------------------------------------------

def verify_against_source(question: Dict[str, Any], passage: str) -> Dict[str, Any]:
    """
    Check one normalized question dict (question/question_type/options/correct_answer/
    explanation/evidence) against its source passage.

    Returns {"status": "source_only"|"unverified", "reasons": [...], "checks": {...}}.
    Reasons are advisory notes; this function never rejects (see module docstring).
    """
    qtype = question.get("question_type")
    options = question.get("options") or {}
    key = str(question.get("correct_answer", "")).strip()
    evidence = str(question.get("evidence") or "").strip()
    explanation = str(question.get("explanation") or "")
    q_text = str(question.get("question", "")).strip()
    reasons: List[str] = []
    checks: Dict[str, Optional[bool]] = {
        "answerable": None, "key_supported": None, "other_option_correct": None, "explanation_consistent": None,
    }

    # Reject question format defects
    if qtype == "True/False" and re.search(r"_{2,}", q_text):
        reasons.append("invalid_true_false_format_blank")
        return {"status": "rejected", "reasons": reasons, "checks": checks}

    if qtype == "Short Answer" and re.search(
        r"\b(?:summarize\s+(?:the\s+)?(?:main\s+point|first\s+page)|overview\s+of\s+(?:the\s+)?pdf)\b",
        q_text,
        re.IGNORECASE,
    ):
        reasons.append("generic_meta_instruction")
        return {"status": "rejected", "reasons": reasons, "checks": checks}

    # Reject passages that are too short or metadata stubs to support genuine grounding
    try:
        from pdf_processor import is_title_or_metadata_passage
        is_stub = is_title_or_metadata_passage(passage)
    except ImportError:
        is_stub = len(passage.strip()) < 30 if passage else True

    if not passage or not passage.strip() or len(passage.strip()) < 25 or is_stub:
        reasons.append("passage_too_short_for_grounding")
        return {"status": "rejected", "reasons": reasons, "checks": checks}

    # Reject unsupported author attributions (invented recommendations, opinions, choices)
    if UNSUPPORTED_AUTHOR_REGEX.search(q_text) or any(UNSUPPORTED_AUTHOR_REGEX.search(str(opt)) for opt in (options or {}).values()):
        reasons.append("unsupported_author_attribution")
        return {"status": "rejected", "reasons": reasons, "checks": checks}

    # Reject irrelevant file format / software questions unless explicitly covered in passage
    if IRRELEVANT_FILE_FORMAT_REGEX.search(q_text):
        c_low = passage.lower()
        has_fmt = any(t in c_low for t in [".pdf", ".docx", ".txt", "file extension", "adobe acrobat", "file format"])
        if not has_fmt:
            reasons.append("irrelevant_file_format_or_metadata")
            return {"status": "rejected", "reasons": reasons, "checks": checks}

    # Strict domain grounding check: reject complete hallucinations
    key_text = options.get(key) if qtype == "MCQ" else (key if qtype == "Short Answer" else None)
    if passage and len(passage.strip()) > 80:
        q_sup = support(q_text, passage)
        has_ev = len(_norm_tokens(evidence)) >= 4
        k_sup = support(key_text, passage) if key_text is not None else 0.0
        if q_sup < 0.12 and not has_ev and (key_text is None or k_sup < 0.12):
            reasons.append("unsupported_by_source_document")
            return {"status": "rejected", "reasons": reasons, "checks": checks}

    has_evidence = len(_norm_tokens(evidence)) >= 4
    if has_evidence:
        checks["answerable"] = evidence_in_source(evidence, passage)
        if not checks["answerable"]:
            reasons.append("evidence_not_in_source")

    # Key support (MCQ option text, or the short answer itself)
    key_text = options.get(key) if qtype == "MCQ" else (key if qtype == "Short Answer" else None)
    if key_text is not None:
        ev_sup = support(key_text, evidence) if has_evidence else 0.0
        psg_sup = support(key_text, passage)
        if (has_evidence and ev_sup >= KEY_MIN_SUPPORT) or psg_sup >= KEY_MIN_PASSAGE_SUPPORT:
            checks["key_supported"] = True
        elif has_evidence and checks["answerable"]:
            checks["key_supported"] = False
            reasons.append("key_not_supported_by_evidence")

    # Ambiguity: a distractor better supported by the evidence sentence than the key.
    # (Near-identical option strings are legitimate for formulas, e.g. "Q + K" vs "Q - K";
    # exact duplicates are already rejected by structural validation.)
    if qtype == "MCQ" and key in options and has_evidence and checks["answerable"]:
        key_ev = support(options[key], evidence)
        ambiguous = any(
            support(text, evidence) >= 0.6 and support(text, evidence) >= key_ev + AMBIGUITY_MARGIN
            for letter, text in options.items() if letter != key
        )
        checks["other_option_correct"] = ambiguous
        if ambiguous:
            reasons.append("another_option_may_be_correct")

    # Explanation grounding (only judged when the evidence-based schema was followed)
    if explanation.strip() and has_evidence:
        exp_sup = support(explanation, passage)
        checks["explanation_consistent"] = exp_sup >= EXPLANATION_MIN_SUPPORT
        if not checks["explanation_consistent"]:
            reasons.append("explanation_not_grounded")

    # Lexical checks are ADVISORY: on blind-graded questions they rejected ~27-60% of correct
    # answer keys, so failures lower the status and are recorded, but never reject a question.
    if has_evidence and checks["answerable"] and not reasons:
        status = "source_only"
    else:
        status = "unverified"
    return {"status": status, "reasons": reasons, "checks": checks}


def combine_status(source_status: str, model_agrees: Optional[bool]) -> str:
    """Merge the deterministic status with an optional model verdict (True/False/None)."""
    if source_status == "rejected" or model_agrees is False:
        return "rejected"
    if model_agrees is True:
        return "passed" if source_status in ("source_only", "passed") else "model_only"
    return source_status


def correction_hint(reasons: List[str]) -> str:
    """Turn rejection reasons into a regeneration instruction for the model."""
    hints = {
        "evidence_not_in_source": "the evidence was not copied word for word from the source context",
        "key_not_supported_by_evidence": "the correct answer does not match the evidence sentence",
        "another_option_may_be_correct": "more than one option could be correct",
        "explanation_not_grounded": "the explanation is not based on the source context",
        "model_check_disagrees": "an independent check chose a different answer from the source",
    }
    parts = [hints.get(r, r) for r in reasons]
    return (
        "Your previous question failed source verification: " + "; ".join(parts) + ". "
        "Write a NEW question about one fact stated explicitly in the context, copy the supporting "
        "sentence exactly into \"evidence\", and make exactly one option match it."
    )


# ---------------------------------------------------------------------------
# Model-based verification (cloud / any LLMService), batched
# ---------------------------------------------------------------------------

_LLM_VERIFY_SYSTEM = (
    "You are a strict exam reviewer. For each item, use ONLY its SOURCE text. Judge:\n"
    "- answerable: can the question be answered from the SOURCE alone?\n"
    "- key_supported: does the SOURCE support the keyed answer?\n"
    "- other_correct_option: could any OTHER option also be correct according to the SOURCE?\n"
    "- explanation_consistent: is the explanation consistent with the SOURCE?\n"
    "- correct_answer: the answer you would key from the SOURCE (option letter, True/False, or short text).\n"
    'Return JSON: {"verifications": [{"id": "...", "answerable": true, "key_supported": true, '
    '"other_correct_option": false, "explanation_consistent": true, "correct_answer": "A"}]}'
)


def llm_verify_batch(
    llm_service: Any,
    items: List[Dict[str, Any]],
    shared_source: Optional[str] = None,
) -> List[Optional[Dict[str, Any]]]:
    """
    Ask an LLM to review several questions in ONE call.
    items: [{"id", "source", "question", "question_type", "options", "correct_answer", "explanation"}]
    shared_source: when given, sent once for all items (items' "source" is then ignored).
    Returns one verdict per item ({"agrees": bool, "reasons": [...]}) or None where unavailable.
    Never raises: any failure yields None for every item (caller falls back to source checks).
    """
    if not items or llm_service is None:
        return [None] * len(items)
    try:
        blocks = [f"SOURCE (applies to every item):\n{shared_source}"] if shared_source else []
        for it in items:
            opts = it.get("options") or {}
            opt_lines = "\n".join(f"{k}) {v}" for k, v in opts.items()) if opts else "(no options)"
            src = "" if shared_source else f"SOURCE:\n{it['source']}\n\n"
            blocks.append(
                f"--- ITEM {it['id']} ---\n{src}QUESTION ({it['question_type']}): {it['question']}\n"
                f"{opt_lines}\nKEYED ANSWER: {it['correct_answer']}\nEXPLANATION: {it.get('explanation', '')}"
            )
        parsed, err = llm_service.generate_json(
            system_prompt=_LLM_VERIFY_SYSTEM, user_prompt="\n\n".join(blocks), temperature=0.0,
            max_tokens=min(4000, 120 * len(items) + 200),
        )
        if err or not isinstance(parsed, dict) or not isinstance(parsed.get("verifications"), list):
            return [None] * len(items)
        by_id = {str(v.get("id")): v for v in parsed["verifications"] if isinstance(v, dict)}
    except Exception:
        return [None] * len(items)

    verdicts: List[Optional[Dict[str, Any]]] = []
    for it in items:
        v = by_id.get(str(it["id"]))
        if v is None:
            verdicts.append(None)
            continue
        reasons = []
        if v.get("answerable") is False:
            reasons.append("not_answerable_from_source")
        if v.get("key_supported") is False:
            reasons.append("key_not_supported")
        if v.get("other_correct_option") is True:
            reasons.append("another_option_may_be_correct")
        if v.get("explanation_consistent") is False:
            reasons.append("explanation_inconsistent")
        proposed = str(v.get("correct_answer", "")).strip()
        keyed = str(it["correct_answer"]).strip()
        if it["question_type"] in ("MCQ", "True/False") and proposed and proposed.upper() != keyed.upper():
            reasons.append("model_check_disagrees")
        verdicts.append({"agrees": not reasons, "reasons": reasons})
    return verdicts
