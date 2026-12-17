"""
local_model_service.py - Supervised Fine-Tuned (LoRA/QLoRA) Local Model Engine for GenQuiz.

Provides:
- Detection of local fine-tuned LoRA adapter weights (fine_tuned_adapter/ or models/genquiz_lora_adapter/)
- Cached loading of base model (Qwen/Qwen2.5-1.5B-Instruct) + PEFT LoRA adapter
- Memory-efficient CPU and GPU (CUDA) inference support
- Strict separation: never routes to external cloud APIs when local mode is selected
- Robust JSON extraction and grounding on uploaded PDF passages
- Placeholder detection: "...", "First"/"Second"/"Third"/"Fourth", and other schema stubs are rejected
- Clear, actionable status and missing-adapter diagnostics
"""

import os
import sys
import json
import re
import math
import inspect
from typing import Dict, Any, List, Optional, Tuple

import time

import perf_metrics

# Candidate paths for the exported LoRA adapter
CANDIDATE_ADAPTER_PATHS = [
    os.path.join("models", "genquiz_lora_v2"),
    "fine_tuned_adapter",
    os.path.join("models", "genquiz_lora_adapter"),
    "genquiz_lora_adapter",
]

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MAX_INPUT_TOKENS = 2048
LOCAL_MAX_NEW_TOKENS = 512
LOCAL_MAX_QUESTIONS = 8  # Safe per-batch generation limit
PARALLEL_MICRO_BATCH_SIZE = 4  # Parallel question generation batch size on GPU
MAX_SUPPORTED_QUESTIONS = int(os.getenv("MAX_SUPPORTED_QUESTIONS", "100"))  # Maximum overall quiz size
MAX_QUIZ_QUESTIONS = MAX_SUPPORTED_QUESTIONS
LOCAL_MAX_RETRIES = 2
DEFAULT_MIN_SUCCESS_RATIO = 0.5  # Accept partial delivery if at least 50% of questions succeed

TYPE_MAX_NEW_TOKENS = {
    "MCQ": 240,
    "True/False": 160,
    "Short Answer": 180,
}


def get_type_max_new_tokens(qtype: str, custom_limit: Optional[int] = None) -> int:
    """Return type-calibrated max_new_tokens to prevent runaway autoregressive generation."""
    default_limit = TYPE_MAX_NEW_TOKENS.get(qtype, 220)
    if custom_limit is not None and custom_limit < default_limit:
        return custom_limit
    return default_limit


def get_min_success_ratio(custom_ratio: Optional[float] = None) -> float:
    """
    Returns the minimum fraction of requested questions (e.g. 0.5 for 50%)
    that must successfully generate and validate for a quiz run to be accepted.
    Priority: custom argument > LOCAL_MIN_SUCCESS_RATIO env var > DEFAULT_MIN_SUCCESS_RATIO.
    """
    if custom_ratio is not None:
        try:
            val = float(custom_ratio)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            pass
    env_val = os.getenv("LOCAL_MIN_SUCCESS_RATIO", "").strip()
    if env_val:
        try:
            val = float(env_val)
            return max(0.0, min(1.0, val))
        except ValueError:
            pass
    return DEFAULT_MIN_SUCCESS_RATIO


def _safe_progress_callback(
    callback: Optional[Any],
    current: int,
    total: int,
    message: str,
    stage: str = "progress",
    **extra: Any,
) -> None:
    """
    Safely invoke progress callback without crashing generation.
    Supports callbacks accepting (current, total, message, stage=..., **extra)
    as well as standard 3-positional argument callbacks (current, total, message).
    """
    if callback is None or not callable(callback):
        return

    try:
        try:
            sig = inspect.signature(callback)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            has_stage = "stage" in sig.parameters
            if accepts_kwargs:
                callback(current, total, message, stage=stage, **extra)
            elif has_stage:
                callback(current, total, message, stage=stage)
            else:
                callback(current, total, message)
        except (ValueError, TypeError):
            callback(current, total, message)
    except Exception:
        # Never let progress callback errors crash generation
        pass

# ---------------------------------------------------------------------------
# Placeholder / stub detection constants
# ---------------------------------------------------------------------------
# These values appear in the old prompt schema example and in the training data.
# The fine-tuned model reproduces them verbatim — we must reject them.
_PLACEHOLDER_QUESTION_VALUES: frozenset = frozenset(
    ["...", "…", "<question>", "question text here", "enter question here",
     "your question here", "sample question", "placeholder", "n/a", "none", ""]
)
# Generic MCQ option labels that were used as schema stubs in the old prompt
_GENERIC_MCQ_OPTIONS: frozenset = frozenset(
    ["first", "second", "third", "fourth",
     "option a", "option b", "option c", "option d",
     "choice a", "choice b", "choice c", "choice d",
     "<option>", "...", "…", ""]
)
# Minimum meaningful lengths to reject stub-length content
_MIN_QUESTION_LEN = 10   # "What is X?" is 10 chars
_MIN_OPTION_LEN   = 3    # single letter is already too short
_MIN_ANSWER_LEN   = 1

# ---------------------------------------------------------------------------
# Strict Grounding & Relevance Rejection Filters
# ---------------------------------------------------------------------------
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
    r"\b(?:upload\s+(?:mechanics|pdf|document)|adobe\s+acrobat|pdf\s+(?:reader|viewer|software|metadata|structure|file[s]?)|(?:open|view|read)\s+pdf(?:\s+file[s]?)?)\b",
    re.IGNORECASE,
)

# Global fallback cache for CLI and unit tests
_GLOBAL_MODEL_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Device / CUDA helpers
# ---------------------------------------------------------------------------

def _is_cuda_oom(error: BaseException) -> bool:
    """Return whether an exception indicates CUDA memory exhaustion."""
    return "cuda" in str(error).lower() and "out of memory" in str(error).lower()


def _clear_cuda_cache() -> None:
    """Release cached CUDA allocations when torch and CUDA are available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def _model_input_device(model):
    """
    Find the device on which model inputs should be placed.
    Prefers the HF `model.device` attribute, then the first parameter's device;
    falls back to "cpu" (e.g. for mocks without parameters).
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    try:
        dev = next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError, RuntimeError):
        return "cpu"
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str) and (dev.startswith("cuda") or dev == "cpu"):
        return dev
    return "cpu"


# ---------------------------------------------------------------------------
# Prompt construction — NO LITERAL PLACEHOLDERS
# ---------------------------------------------------------------------------

def _question_prompt(
    context: str,
    topic: str,
    qtype: str,
    difficulty: str,
    bloom_level: str,
    correction: Optional[str] = None,
    avoid_questions: Optional[List[str]] = None,
    pedagogical_instructions: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Build the system and user prompts for one grounded question.

    IMPORTANT: The JSON field schema description must NOT contain literal "..."
    or generic dummy values such as "First"/"Second"/"Third"/"Fourth" because
    the fine-tuned Qwen model was trained on those stub values and will
    reproduce them verbatim when it sees them in the prompt.

    avoid_questions lists questions already accepted for the same passage so a reused
    passage yields a different question. (A tested "quote the evidence sentence / one
    explicit fact" rule set lowered blind-graded accuracy for the 1.5B model and is
    deliberately not used here.)
    """
    system_prompt = (
        "You are an expert educational assessment author. "
        "Using ONLY information from the SOURCE CONTEXT provided, write one pedagogically "
        "sound quiz question in the requested format. "
        "Return ONLY a raw JSON object — no markdown fences, no explanatory text, no preamble. "
        "Every field must contain real, specific content from the source context."
    )

    if qtype == "MCQ":
        options_instruction = (
            "For an MCQ, the \"options\" field must be a JSON object with exactly four keys "
            "\"A\", \"B\", \"C\", and \"D\". Each value must be a distinct, specific answer "
            "choice derived from the source context — not generic labels like 'First', 'Second', "
            "'Option A', or placeholder text. "
            "The \"correct_answer\" must be exactly one of the letters A, B, C, or D."
        )
        options_schema_note = (
            '"options": {"A": "<specific choice text>", "B": "<specific choice text>", '
            '"C": "<specific choice text>", "D": "<specific choice text>"},\n'
            '  "correct_answer": "A"'
        )
    elif qtype == "True/False":
        options_instruction = (
            "For a True/False question, the \"options\" field must be null. "
            "The \"correct_answer\" must be exactly the word \"True\" or the word \"False\"."
        )
        options_schema_note = '"options": null,\n  "correct_answer": "True"'
    else:
        # Short Answer or Fill in the Blank
        options_instruction = (
            "For a Short Answer question, the \"options\" field must be null. "
            "The \"correct_answer\" must be a concise, specific, factually grounded answer "
            "drawn directly from the source context."
        )
        options_schema_note = '"options": null,\n  "correct_answer": "<specific answer phrase>"'

    schema_example = (
        "Required JSON schema (all fields mandatory, no placeholders):\n"
        "{\n"
        '  "question_id": "Q1",\n'
        '  "question": "<a real, specific question about the source context>",\n'
        f'  "question_type": "{qtype}",\n'
        f'  {options_schema_note},\n'
        '  "explanation": "<why the answer is correct, citing evidence from the context>",\n'
        f'  "topic": "{topic}",\n'
        f'  "difficulty": "{difficulty}"\n'
        "}"
    )

    avoid_block = ""
    if avoid_questions:
        listed = "\n".join(f"- {q}" for q in avoid_questions[:6])
        avoid_block = (
            "\n\nThese questions were already asked about this context. Ask about a DIFFERENT fact "
            f"and do not rephrase them:\n{listed}"
        )

    instruction_block = ""
    if pedagogical_instructions and str(pedagogical_instructions).strip():
        instruction_block = (
            "\n\nPEDAGOGICAL INSTRUCTIONS / EMPHASIS:\n"
            f"{str(pedagogical_instructions).strip()}\n"
            "Adhere strictly to these user instructions while generating the question."
        )

    user_prompt = (
        f"SOURCE CONTEXT:\n{context.strip()}\n\n"
        f"TASK:\n"
        f"Write one {difficulty}-level {qtype} question strictly grounded in the source context above.\n"
        f"Bloom's Taxonomy level: {bloom_level}\n\n"
        "STRICT GROUNDING RULES:\n"
        "- Test an actual technical concept, fact, command, definition, or explanation from the context.\n"
        "- NEVER invent author recommendations, opinions, choices, or attributions (e.g. never ask 'Why does Dr./Prof. X recommend...').\n"
        "- NEVER ask questions about file extensions (.pdf, .docx, .txt), PDF viewers, or document upload mechanics unless explicitly taught in the text.\n"
        "- The correct answer must be directly supported by the context.\n\n"
        f"{options_instruction}\n\n"
        f"{schema_example}"
        f"{avoid_block}"
        f"{instruction_block}"
    )

    if correction:
        user_prompt += (
            f"\n\nPREVIOUS ATTEMPT WAS REJECTED: {correction}\n"
            "Please correct the issue and return only valid JSON."
        )

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Placeholder / stub detection
# ---------------------------------------------------------------------------

def _is_placeholder(text: str) -> bool:
    """Return True if the text is a generic stub / placeholder value."""
    if text is None:
        return True
    t = str(text).strip().lower()
    return t in _PLACEHOLDER_QUESTION_VALUES


def _is_generic_option(text: str) -> bool:
    """Return True if an MCQ option text is a generic placeholder."""
    if text is None:
        return True
    t = str(text).strip().lower()
    return t in _GENERIC_MCQ_OPTIONS or len(t) < _MIN_OPTION_LEN


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Known cross-domain collision dictionaries to catch hallucinated answer keys
_CROSS_DOMAIN_PAIRS = [
    (
        {"cybercrime", "cyberterrorism", "cybersecurity", "malware", "phishing", "ransomware", "unauthorized access", "computer crime", "hacking", "firewall"},
        {"positional encoding", "transformer", "self-attention", "multi-head attention", "encoder-decoder", "token embedding"},
        "Cybersecurity",
        "Transformers / NLP"
    ),
    (
        {"sorting", "quicksort", "mergesort", "binary search", "linked list", "binary tree"},
        {"positional encoding", "self-attention", "gradient descent", "backpropagation", "convolution"},
        "Data Structures / Algorithms",
        "Deep Learning"
    ),
]


def _validate_local_question(
    question: Dict[str, Any],
    expected_type: str,
    expected_topic: str,
    expected_difficulty: str,
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate and normalize one local model question.

    Raises ValueError with a descriptive message when:
    - Required fields are missing or empty.
    - Question text is a placeholder (e.g., "...").
    - MCQ options are generic stubs (e.g., "First", "Second", "Third", "Fourth").
    - Correct_answer is not consistent with the question type.
    - question_type does not match expected_type.
    - Question and answer exhibit an obvious cross-domain mismatch (e.g. cybercrime vs positional encoding).
    """
    if not isinstance(question, dict):
        raise ValueError("Question output must be a JSON object.")

    # ── Field presence ──────────────────────────────────────────────────────
    required = ["question", "question_type", "correct_answer", "explanation"]
    missing = [f for f in required if not str(question.get(f, "")).strip()]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    # ── question_type ────────────────────────────────────────────────────────
    qtype = str(question["question_type"]).strip()
    if qtype != expected_type:
        raise ValueError(f"question_type must be '{expected_type}', got '{qtype}'")

    # ── question text quality ────────────────────────────────────────────────
    q_text = str(question["question"]).strip()
    if _is_placeholder(q_text):
        raise ValueError(
            f"question text is a placeholder ('{q_text}'). "
            "A real question grounded in the source context is required."
        )
    if len(q_text) < _MIN_QUESTION_LEN:
        raise ValueError(
            f"question text is too short ({len(q_text)} chars): '{q_text}'. "
            f"Minimum {_MIN_QUESTION_LEN} characters required."
        )

    # ── Unsupported author attribution & irrelevant file format checks ───────
    if UNSUPPORTED_AUTHOR_REGEX.search(q_text):
        raise ValueError(
            f"Unsupported author attribution in question: '{q_text}'. "
            "Questions must test technical concepts and facts from the text, not author opinions or recommendations."
        )

    if IRRELEVANT_FILE_FORMAT_REGEX.search(q_text):
        ctx_has_format = False
        if context:
            c_low = context.lower()
            ctx_has_format = any(t in c_low for t in [".pdf", ".docx", ".txt", "file extension", "adobe acrobat", "file format"])
        if not ctx_has_format:
            raise ValueError(
                f"Irrelevant file format or metadata question: '{q_text}'. "
                "Questions about file extensions or PDF mechanics are not present in source context."
            )



    # ── explanation quality ──────────────────────────────────────────────────
    explanation = str(question["explanation"]).strip()
    if _is_placeholder(explanation):
        raise ValueError(
            "explanation is a placeholder. A real educational explanation is required."
        )

    # ── MCQ-specific validation ──────────────────────────────────────────────
    options = question.get("options")
    if expected_type == "MCQ":
        if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
            raise ValueError(
                "MCQ options must be a JSON object with exactly the keys A, B, C, and D."
            )
        # Check every option for placeholder / generic values
        for letter in ("A", "B", "C", "D"):
            opt_text = str(options.get(letter, "")).strip()
            if _is_generic_option(opt_text):
                raise ValueError(
                    f"MCQ option {letter} is a generic placeholder ('{opt_text}'). "
                    "All four options must be distinct, specific answer choices from the source context."
                )
            if UNSUPPORTED_AUTHOR_REGEX.search(opt_text):
                raise ValueError(
                    f"MCQ option {letter} contains unsupported author attribution: '{opt_text}'."
                )
            if IRRELEVANT_FILE_FORMAT_REGEX.search(opt_text):
                ctx_has_format = False
                if context:
                    c_low = context.lower()
                    ctx_has_format = any(t in c_low for t in [".pdf", ".docx", ".txt", "file extension", "adobe acrobat", "file format"])
                if not ctx_has_format:
                    raise ValueError(
                        f"MCQ option {letter} contains irrelevant file format or software trivia: '{opt_text}'."
                    )
        # Require distinct options (case-insensitive)
        texts = [str(options[k]).strip().lower() for k in ("A", "B", "C", "D")]
        if len(set(texts)) < 4:
            raise ValueError("MCQ options must be distinct — duplicate options found.")
        # Validate correct_answer
        answer = str(question["correct_answer"]).strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            raise ValueError(
                f"MCQ correct_answer must be one of A, B, C, or D; got '{question['correct_answer']}'."
            )
        question["correct_answer"] = answer
    else:
        # Non-MCQ must not have options
        if options is not None:
            raise ValueError(f"{expected_type} options must be null.")

    # ── True/False validation ────────────────────────────────────────────────
    if expected_type == "True/False":
        if re.search(r"_{2,}", q_text):
            raise ValueError(
                f"True/False question stem must be a declarative statement, but contains fill-in-the-blank syntax: '{q_text}'."
            )
        if re.search(r"\b(?:option\s+)?[A-D][\)\.:]\s+", q_text, re.IGNORECASE):
            raise ValueError("True/False question stem contains multiple-choice option markers.")
        if q_text.strip().endswith("?") and q_text.lower().startswith(("what ", "which ", "how ", "why ", "where ", "when ", "who ")):
            raise ValueError(f"True/False question stem cannot be an open interrogative question: '{q_text}'.")
        answer = str(question["correct_answer"]).strip().lower()
        if answer not in {"true", "false"}:
            raise ValueError(
                f"True/False correct_answer must be 'True' or 'False'; got '{question['correct_answer']}'."
            )
        question["correct_answer"] = answer.capitalize()

    # ── Short Answer validation ──────────────────────────────────────────────
    if expected_type == "Short Answer":
        if re.search(
            r"\b(?:summarize\s+(?:the\s+)?(?:main\s+point|first\s+page)|overview\s+of\s+(?:the\s+)?pdf|read\s+(?:the\s+)?document)\b",
            q_text,
            re.IGNORECASE,
        ):
            raise ValueError(f"Short answer question is a generic meta-instruction: '{q_text}'.")
        sa_ans = str(question["correct_answer"]).strip()
        if _is_placeholder(sa_ans) or len(sa_ans) < _MIN_ANSWER_LEN:
            raise ValueError(
                f"Short Answer correct_answer is empty or a placeholder ('{sa_ans}'). "
                "A specific grounded answer is required."
            )

        q_lower = q_text.lower()
        a_lower = sa_ans.lower()

        # Check for cross-domain collision (e.g. cybercrime vs positional encoding)
        for dom_a_keys, dom_b_keys, dom_a_name, dom_b_name in _CROSS_DOMAIN_PAIRS:
            q_in_a = any(k in q_lower for k in dom_a_keys)
            q_in_b = any(k in q_lower for k in dom_b_keys)
            a_in_a = any(k in a_lower for k in dom_a_keys)
            a_in_b = any(k in a_lower for k in dom_b_keys)

            if q_in_a and not q_in_b and a_in_b and not a_in_a:
                raise ValueError(
                    f"Question-answer domain mismatch detected: Question discusses {dom_a_name} "
                    f"('{q_text[:60]}...'), but expected answer discusses {dom_b_name} ('{sa_ans[:60]}...')."
                )
            if q_in_b and not q_in_a and a_in_a and not a_in_b:
                raise ValueError(
                    f"Question-answer domain mismatch detected: Question discusses {dom_b_name} "
                    f"('{q_text[:60]}...'), but expected answer discusses {dom_a_name} ('{sa_ans[:60]}...')."
                )

        if context:
            ctx_lower = str(context).lower()
            stop = {"that", "this", "with", "from", "have", "were", "what", "which", "will", "when", "does", "been", "into", "more"}
            a_words = [w for w in re.findall(r"\b[a-zA-Z]{4,}\b", a_lower) if w not in stop]
            if len(a_words) >= 2:
                has_overlap = any(w in q_lower or w in ctx_lower for w in a_words)
                if not has_overlap:
                    raise ValueError(
                        f"Ungrounded answer: Expected answer '{sa_ans}' has no conceptual overlap "
                        f"with either the question ('{q_text[:50]}...') or the source context."
                    )

    # ── Normalise fields ─────────────────────────────────────────────────────
    question["question_id"] = str(question.get("question_id") or "").strip()
    question["question"]    = q_text
    question["question_type"] = qtype
    question["explanation"] = explanation
    question["topic"]       = str(question.get("topic") or expected_topic).strip()
    question["difficulty"]  = str(question.get("difficulty") or expected_difficulty).strip()
    return question


def _failure_label(err: Optional[str]) -> str:
    """Map a generation/validation error to a coarse, text-free label for timing reports."""
    msg = str(err or "").lower()
    if msg.startswith("local_"):
        return msg.split(":", 1)[0].strip().upper()
    if msg.startswith("verification failed:"):
        first_reason = msg.split(":", 1)[1].split(",")[0].strip()
        return f"verification_{first_reason}" if first_reason else "verification"
    for needle, label in (
        ("unsupported author attribution", "unsupported_author_attribution"),
        ("irrelevant file format", "irrelevant_file_format"),
        ("ungrounded question stem", "ungrounded_question"),
        ("duplicate", "duplicate"),
        ("question_type must be", "wrong_question_type"),
        ("missing required field", "missing_field"),
        ("placeholder", "placeholder"),
        ("too short", "too_short"),
        ("options must", "mcq_options_invalid"),
        ("distinct", "mcq_options_duplicate"),
        ("correct_answer", "answer_invalid"),
        ("domain mismatch", "domain_mismatch"),
        ("ungrounded", "ungrounded_answer"),
        ("shape mismatch", "batch_shape_mismatch"),
    ):
        if needle in msg:
            return label
    return "other"


# ---------------------------------------------------------------------------
# Token decoding
# ---------------------------------------------------------------------------

def _decode_generated_text(
    outputs,
    input_token_count: int,
    tokenizer,
    max_new_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    """Decode only newly generated tokens and report truncation metadata."""
    sequence = outputs[0]
    generated_token_count = int(sequence.shape[-1]) - input_token_count
    text = tokenizer.decode(
        sequence[input_token_count:], skip_special_tokens=True
    ).strip()
    return text, {
        "input_tokens": input_token_count,
        "generated_tokens": generated_token_count,
        "hit_token_limit": generated_token_count >= max_new_tokens,
        "empty": not bool(text),
    }


# ---------------------------------------------------------------------------
# Adapter discovery
# ---------------------------------------------------------------------------

def resolve_adapter_path(custom_path: Optional[str] = None) -> Optional[str]:
    """Finds an existing adapter directory with adapter_config.json."""
    if custom_path:
        if os.path.isdir(custom_path) and os.path.exists(
            os.path.join(custom_path, "adapter_config.json")
        ):
            return custom_path
        return None

    env_path = os.getenv("LORA_ADAPTER_PATH", "").strip()
    if env_path and os.path.isdir(env_path):
        if os.path.exists(os.path.join(env_path, "adapter_config.json")):
            return env_path

    for path in CANDIDATE_ADAPTER_PATHS:
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json")):
            return path

    return None


def get_adapter_status(custom_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Returns inspection details about local LoRA adapter availability without
    attempting expensive model loads.
    """
    resolved = resolve_adapter_path(custom_path)
    if resolved:
        has_safetensors = os.path.exists(os.path.join(resolved, "adapter_model.safetensors"))
        has_bin = os.path.exists(os.path.join(resolved, "adapter_model.bin"))
        has_weights = has_safetensors or has_bin

        base_model_name = DEFAULT_BASE_MODEL
        try:
            cfg_path = os.path.join(resolved, "adapter_config.json")
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                base_model_name = cfg.get("base_model_name_or_path", DEFAULT_BASE_MODEL)
        except Exception:
            pass

        is_4bit = is_4bit_quantization_enabled()
        merge = is_lora_merge_enabled() and not is_4bit
        mode_str = "4-bit NF4 Quantized" if is_4bit else (
            "BF16/FP16, LoRA merged in memory" if merge else "BF16/FP16"
        )
        return {
            "is_available": True,
            "has_weights": has_weights,
            "adapter_path": resolved,
            "base_model": base_model_name,
            "load_in_4bit": is_4bit,
            "merge_lora": merge,
            "message": (
                f"Fine-tuned LoRA adapter detected at '{resolved}' "
                f"(Base: {base_model_name}, Mode: {mode_str})"
            ),
        }
    else:
        target_path = custom_path or "fine_tuned_adapter"
        return {
            "is_available": False,
            "has_weights": False,
            "adapter_path": target_path,
            "base_model": DEFAULT_BASE_MODEL,
            "load_in_4bit": is_4bit_quantization_enabled(),
            "merge_lora": is_lora_merge_enabled() and not is_4bit_quantization_enabled(),
            "message": (
                f"LoRA adapter weights not found at '{target_path}'.\n"
                "Please run 'GenQuiz_FineTuning.ipynb' in Google Colab (free T4 GPU), "
                f"download the zipped adapter, and extract it to '{target_path}/'."
            ),
        }


# ---------------------------------------------------------------------------
# Quantization helpers
# ---------------------------------------------------------------------------

def is_4bit_quantization_enabled() -> bool:
    """
    Return True if 4-bit NF4 quantization is enabled via LOCAL_LOAD_IN_4BIT env var.
    Preserves existing BF16/FP16 default behaviour unless explicitly set to truthy.
    """
    val = os.getenv("LOCAL_LOAD_IN_4BIT", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def is_lora_merge_enabled() -> bool:
    """
    Return True unless LOCAL_MERGE_LORA is set to a falsy value ('0', 'false', 'no', 'off').
    Merging folds the LoRA weights into the base weights IN MEMORY only (never saved to disk);
    it is applied in BF16/FP16 mode only and is always skipped for 4-bit NF4 loading.
    """
    val = os.getenv("LOCAL_MERGE_LORA", "").strip().lower()
    return val not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model_and_tokenizer(
    base_model_name: str,
    adapter_path: str,
    load_in_4bit: bool = False,
    merge_lora: bool = False,
):
    """
    Internal loader: attaches the LoRA adapter to the base causal LM.
    Supports optional 4-bit NF4 quantization via BitsAndBytesConfig when load_in_4bit=True.
    Preserves default BF16/FP16 precision when load_in_4bit=False.
    When merge_lora=True (BF16/FP16 only), the adapter is merged into the base weights
    in memory via merge_and_unload(); nothing is written to disk. If merging fails,
    a clean unmerged PEFT model is reloaded instead.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # float16 on GPU, float32 on CPU; prefer bfloat16 when supported
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tok_source = (
        adapter_path
        if os.path.exists(os.path.join(adapter_path, "tokenizer_config.json"))
        else base_model_name
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Base model ───────────────────────────────────────────────────────────
    quant_config = None
    if load_in_4bit:
        if device != "cuda":
            raise RuntimeError(
                "LOCAL_QUANTIZATION_ERROR: 4-bit NF4 quantization requires a CUDA GPU, "
                "but CUDA is not available in the current environment."
            )
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes
        except ImportError as exc:
            raise RuntimeError(
                f"LOCAL_QUANTIZATION_ERROR: bitsandbytes is required for 4-bit NF4 quantization: {exc}"
            )

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    try:
        if quant_config is not None:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=quant_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                dtype=dtype,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
            )
    except Exception as exc:
        if quant_config is not None:
            raise RuntimeError(
                f"LOCAL_QUANTIZATION_LOAD_ERROR: Failed to load base model '{base_model_name}' "
                f"with 4-bit NF4 quantization: {exc}"
            )
        raise

    # ── LoRA adapter ─────────────────────────────────────────────────────────
    try:
        model = PeftModel.from_pretrained(base_model, adapter_path)
    except Exception as exc:
        raise RuntimeError(
            f"LOCAL_ADAPTER_LOAD_ERROR: Failed to attach LoRA adapter from '{adapter_path}': {exc}"
        )
    # ── Optional in-memory LoRA merge (never for 4-bit; never saved to disk) ─
    lora_merged = False
    if merge_lora and not load_in_4bit:
        merge_t0 = time.perf_counter()
        try:
            model = model.merge_and_unload()
            lora_merged = True
        except Exception as exc:
            # A partially merged model may hold mixed weights: discard it and
            # reload a clean, unmerged PEFT model instead.
            print(
                f"[GenQuiz] LoRA merge failed ({exc}); reloading the unmerged adapter.",
                file=sys.stderr,
            )
            perf_metrics.set_meta(lora_merge_error=type(exc).__name__)
            del model, base_model
            _clear_cuda_cache()
            return _load_model_and_tokenizer(
                base_model_name, adapter_path, load_in_4bit=load_in_4bit, merge_lora=False
            )
        perf_metrics.set_meta(lora_merge_s=round(time.perf_counter() - merge_t0, 4))

    model.eval()

    if device == "cpu":
        model.to("cpu")

    perf_metrics.mark_model_loaded()
    perf_metrics.set_meta(model_cold_load=True, lora_merged=lora_merged)
    return model, tokenizer


def _observer_kwargs(timer) -> Dict[str, Any]:
    """Extra generate() kwargs for the timing observer; empty when not recording."""
    if timer is None:
        return {}
    from transformers import LogitsProcessorList
    return {"logits_processor": LogitsProcessorList([timer])}


def load_cached_peft_model(
    base_model_name: Optional[str] = None,
    adapter_path: Optional[str] = None,
    load_in_4bit: Optional[bool] = None,
    merge_lora: Optional[bool] = None,
):
    """
    Loads and caches the fine-tuned model and tokenizer in memory.
    Uses st.cache_resource under Streamlit; module-level dict otherwise.

    Quantization mode is determined by:
    1. Explicit load_in_4bit argument if provided (True or False).
    2. LOCAL_LOAD_IN_4BIT environment variable ('1', 'true', 'yes', 'on').
    3. Defaults to False (preserving existing BF16/FP16 behavior).

    LoRA merging: explicit merge_lora argument, else LOCAL_MERGE_LORA (enabled by default).
    Always disabled for 4-bit loading. Merged and unmerged models use separate cache keys.
    """
    resolved_path = resolve_adapter_path(adapter_path)
    if not resolved_path:
        target = adapter_path or "fine_tuned_adapter"
        raise FileNotFoundError(
            f"LORA_ADAPTER_NOT_FOUND: The fine-tuned LoRA adapter was not found at '{target}'.\n"
            "Please train the model using 'GenQuiz_FineTuning.ipynb' in Google Colab, download "
            f"the zip archive, and extract it to '{target}/'."
        )

    status = get_adapter_status(resolved_path)
    effective_base = base_model_name or status["base_model"]
    if base_model_name and status["base_model"] != base_model_name:
        raise ValueError(
            "LORA_BASE_MODEL_MISMATCH: Adapter expects "
            f"'{status['base_model']}', but '{base_model_name}' was requested."
        )

    effective_4bit = is_4bit_quantization_enabled() if load_in_4bit is None else bool(load_in_4bit)
    effective_merge = (is_lora_merge_enabled() if merge_lora is None else bool(merge_lora)) and not effective_4bit
    cache_key = f"{effective_base}::{resolved_path}::4bit={effective_4bit}::merge={effective_merge}"

    # ── Streamlit cache ───────────────────────────────────────────────────────
    try:
        import streamlit as st
        if hasattr(st, "cache_resource"):
            @st.cache_resource(show_spinner="Loading Fine-Tuned Local LLM & LoRA Adapter…")
            def _streamlit_cached_loader(b_name: str, a_path: str, in_4bit: bool, merge: bool):
                return _load_model_and_tokenizer(b_name, a_path, load_in_4bit=in_4bit, merge_lora=merge)
            return _streamlit_cached_loader(effective_base, resolved_path, effective_4bit, effective_merge)
    except Exception:
        pass

    # ── Module-level cache (tests / CLI) ──────────────────────────────────────
    if cache_key not in _GLOBAL_MODEL_CACHE:
        _GLOBAL_MODEL_CACHE[cache_key] = _load_model_and_tokenizer(
            effective_base, resolved_path, load_in_4bit=effective_4bit, merge_lora=effective_merge
        )
    return _GLOBAL_MODEL_CACHE[cache_key]


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def clean_local_json_text(text: str) -> str:
    """Strip markdown code fences, repair common token syntax slips, and isolate the first complete JSON object."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"```$", "", cleaned).strip()

    first_brace = cleaned.find("{")
    last_brace  = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace : last_brace + 1]

    # Repair common autoregressive JSON token slips (e.g. repeated quotes/commas, trailing commas)
    cleaned = re.sub(r'",\s*",\s*"', '", "', cleaned)
    cleaned = re.sub(r',\s*}', '}', cleaned)
    cleaned = re.sub(r',\s*\]', ']', cleaned)

    return cleaned.strip()


# ---------------------------------------------------------------------------
# Single-question generation
# ---------------------------------------------------------------------------

def generate_single_question_local(
    context: str,
    topic: str,
    qtype: str,
    difficulty: str,
    bloom_level: str,
    model,
    tokenizer,
    temperature: float = 0.4,
    max_new_tokens: Optional[int] = None,
    correction: Optional[str] = None,
    avoid_questions: Optional[List[str]] = None,
    pedagogical_instructions: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Generate one structured, grounded question using the fine-tuned model.
    Optimized with torch.inference_mode(), KV-caching, type-calibrated max_new_tokens,
    and explicit Qwen EOS token (<|im_end|>) termination.
    """
    import torch

    with perf_metrics.stage("prompt_construction"):
        system_prompt, user_prompt = _question_prompt(
            context, topic, qtype, difficulty, bloom_level, correction=correction,
            avoid_questions=avoid_questions,
            pedagogical_instructions=pedagogical_instructions,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]

    try:
        with perf_metrics.stage("prompt_construction"):
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        with perf_metrics.stage("tokenization"):
            inputs = tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=LOCAL_MAX_INPUT_TOKENS,
            )
            device = _model_input_device(model)
            inputs = {k: v.to(device) for k, v in inputs.items()}

        effective_max_new = get_type_max_new_tokens(qtype, max_new_tokens)

        # Build comprehensive EOS IDs for chat template stopping
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [tokenizer.eos_token_id]
        if im_end_id and im_end_id != tokenizer.eos_token_id and isinstance(im_end_id, int):
            eos_ids.append(im_end_id)

        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

        timer = perf_metrics.generation_timer()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=effective_max_new,
                temperature=max(0.05, temperature),
                do_sample=temperature > 0.05,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                use_cache=True,
                **_observer_kwargs(timer),
            )
        perf_metrics.finish_generation_timer(timer, batch_size=1)

        with perf_metrics.stage("parsing"):
            raw_text, meta = _decode_generated_text(
                outputs,
                inputs["input_ids"].shape[1],
                tokenizer,
                effective_max_new,
            )

            if meta["empty"]:
                return None, "LOCAL_EMPTY_OUTPUT: Model produced an empty response."

            cleaned_json = clean_local_json_text(raw_text)
            if not cleaned_json:
                return None, f"LOCAL_NO_JSON: No JSON object found in model output. Raw: {raw_text[:200]!r}"

            try:
                parsed = json.loads(cleaned_json)
            except json.JSONDecodeError as jde:
                return None, f"LOCAL_INVALID_JSON: {jde}. Raw: {cleaned_json[:200]!r}"

            return parsed, None

    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            _clear_cuda_cache()
            return None, (
                "LOCAL_CUDA_OOM: GPU memory was exhausted. "
                "Try requesting fewer questions or switching to Demo Mode."
            )
        return None, f"LOCAL_RUNTIME_ERROR: {exc}"
    except Exception as exc:
        return None, f"LOCAL_INFERENCE_ERROR: {exc}"


def generate_questions_local_parallel(
    items_specs: List[Dict[str, Any]],
    model,
    tokenizer,
    temperature: float = 0.4,
) -> List[Tuple[Optional[Dict[str, Any]], Optional[str]]]:
    """
    Generate multiple questions in parallel using a single batched forward pass
    with left-padding and torch.inference_mode().

    items_specs: list of dicts with keys:
      - context: str
      - topic: str
      - qtype: str
      - difficulty: str
      - bloom_level: str
      - correction: Optional[str]
    Returns a list of (parsed_json, error_msg) in the same order as items_specs.
    """
    if not items_specs:
        return []

    import torch

    prompts = []
    with perf_metrics.stage("prompt_construction"):
        for spec in items_specs:
            sys_p, usr_p = _question_prompt(
                context=spec["context"],
                topic=spec["topic"],
                qtype=spec["qtype"],
                difficulty=spec["difficulty"],
                bloom_level=spec["bloom_level"],
                correction=spec.get("correction"),
                avoid_questions=spec.get("avoid_questions"),
                pedagogical_instructions=spec.get("pedagogical_instructions"),
            )
            formatted = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(formatted)

    batch_max_new = max(get_type_max_new_tokens(spec["qtype"]) for spec in items_specs)

    orig_padding_side = tokenizer.padding_side
    orig_pad_token_id = tokenizer.pad_token_id

    try:
        tokenizer.padding_side = "left"
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        tokenizer.pad_token_id = pad_id

        with perf_metrics.stage("tokenization"):
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=LOCAL_MAX_INPUT_TOKENS,
            )
            device = _model_input_device(model)
            inputs = {k: v.to(device) for k, v in inputs.items()}

        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [tokenizer.eos_token_id]
        if im_end_id and im_end_id != tokenizer.eos_token_id and isinstance(im_end_id, int):
            eos_ids.append(im_end_id)

        timer = perf_metrics.generation_timer()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=batch_max_new,
                temperature=max(0.05, temperature),
                do_sample=temperature > 0.05,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                use_cache=True,
                **_observer_kwargs(timer),
            )
        perf_metrics.finish_generation_timer(timer, batch_size=len(items_specs))

        if outputs is None or len(outputs) != len(items_specs):
            # Shape mismatch (e.g. mocked generator in test), return error to trigger fallback
            return [(None, "LOCAL_BATCH_SHAPE_MISMATCH")] * len(items_specs)

        input_len = inputs["input_ids"].shape[1]
        results = []
        with perf_metrics.stage("parsing"):
            for i in range(len(items_specs)):
                gen_tokens = outputs[i][input_len:]
                text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                if not text:
                    results.append((None, "LOCAL_EMPTY_OUTPUT: Model produced an empty response."))
                    continue
                cleaned_json = clean_local_json_text(text)
                if not cleaned_json:
                    results.append((None, f"LOCAL_NO_JSON: No JSON object found in output. Raw: {text[:150]!r}"))
                    continue
                try:
                    parsed = json.loads(cleaned_json)
                    results.append((parsed, None))
                except json.JSONDecodeError as jde:
                    results.append((None, f"LOCAL_INVALID_JSON: {jde}. Raw: {cleaned_json[:150]!r}"))
        return results

    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            _clear_cuda_cache()
            return [(None, "LOCAL_CUDA_OOM")] * len(items_specs)
        return [(None, f"LOCAL_RUNTIME_ERROR: {exc}")] * len(items_specs)
    except Exception as exc:
        return [(None, f"LOCAL_INFERENCE_ERROR: {exc}")] * len(items_specs)
    finally:
        tokenizer.padding_side = orig_padding_side
        tokenizer.pad_token_id = orig_pad_token_id


# ---------------------------------------------------------------------------
# Answer-key self-check (independent re-solve by the local model)
# ---------------------------------------------------------------------------

_SELF_CHECK_SYSTEM = (
    "You are a strict exam checker. Use ONLY the source context. "
    "Choose the single option that the context explicitly supports. Reply with the answer only."
)


def self_check_answers_batch(
    items: List[Dict[str, Any]],
    model,
    tokenizer,
) -> List[Optional[bool]]:
    """
    Re-solve MCQ / True-False questions from their passage with greedy decoding and compare
    with the keyed answer. MCQs are solved twice (original and reversed option order) and
    count as disagreeing if either run picks a different option.

    Measured on 80 blind-graded questions: catches ~26% of wrong keys and falsely flags ~7%
    of correct ones. The local model shares its own misconceptions, so this is a weak,
    cheap signal, not a guarantee.

    items: [{"question", "question_type", "options", "correct_answer", "passage"}]
    Returns per item: True (agrees), False (disagrees) or None (not checkable / unavailable).
    Never raises.
    """
    results: List[Optional[bool]] = [None] * len(items)
    try:
        import torch
        if not isinstance(model, torch.nn.Module):
            return results
        jobs = []  # (item_index, prompt, letter_map or None)
        for i, it in enumerate(items):
            qtype = it.get("question_type")
            if qtype == "MCQ" and isinstance(it.get("options"), dict) and set(it["options"]) == {"A", "B", "C", "D"}:
                for order in (("A", "B", "C", "D"), ("D", "C", "B", "A")):
                    shown = "\n".join(f"{new}) {it['options'][old]}" for new, old in zip("ABCD", order))
                    user = (f"SOURCE CONTEXT:\n{it['passage']}\n\nQUESTION: {it['question']}\n{shown}\n\n"
                            "Answer with the letter only:")
                    jobs.append((i, user, dict(zip("ABCD", order))))
            elif qtype == "True/False":
                user = (f"SOURCE CONTEXT:\n{it['passage']}\n\nSTATEMENT: {it['question']}\n\n"
                        "Is the statement True or False according to the context? Answer True or False only:")
                jobs.append((i, user, None))
        if not jobs:
            return results

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": _SELF_CHECK_SYSTEM}, {"role": "user", "content": u}],
                tokenize=False, add_generation_prompt=True,
            )
            for _, u, _ in jobs
        ]
        orig_side = tokenizer.padding_side
        try:
            tokenizer.padding_side = "left"
            with perf_metrics.stage("self_check"):
                enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                                max_length=LOCAL_MAX_INPUT_TOKENS)
                enc = {k: v.to(_model_input_device(model)) for k, v in enc.items()}
                with torch.inference_mode():
                    out = model.generate(
                        **enc, max_new_tokens=3, do_sample=False,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
        finally:
            tokenizer.padding_side = orig_side

        input_len = enc["input_ids"].shape[1]
        verdicts: Dict[int, List[bool]] = {}
        for j, (i, _, letter_map) in enumerate(jobs):
            text = tokenizer.decode(out[j][input_len:], skip_special_tokens=True).strip()
            key = str(items[i]["correct_answer"]).strip()
            if letter_map is not None:
                m = re.search(r"\b([ABCD])\b", text.upper())
                if not m:
                    continue
                verdicts.setdefault(i, []).append(letter_map[m.group(1)] == key.upper())
            else:
                m = re.search(r"\b(true|false)\b", text.lower())
                if not m:
                    continue
                verdicts.setdefault(i, []).append(m.group(1) == key.lower())
        for i, v in verdicts.items():
            results[i] = all(v)
        perf_metrics.incr("self_check_items", len(verdicts))
    except Exception:
        return [None] * len(items)
    return results


def _source_verify(q: Dict[str, Any], passage: str) -> Dict[str, Any]:
    """Deterministic source verification (no-op result when verification is disabled)."""
    import answer_verifier
    if not answer_verifier.verification_enabled():
        return {"status": None, "reasons": [], "checks": {}}
    with perf_metrics.stage("source_verification"):
        return answer_verifier.verify_against_source(q, passage)


def _local_self_check_enabled() -> bool:
    import answer_verifier
    return answer_verifier.verification_enabled() and answer_verifier.model_verifier_mode("local") == "local"


# ---------------------------------------------------------------------------
# Deduplication & Batch Orchestration
# ---------------------------------------------------------------------------

def normalize_question_for_dedup(text: str) -> str:
    """Strip punctuation, lowercase, and remove common interrogative leading phrases."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    cleaned = re.sub(
        r"^(what\s+is|what\s+are|which\s+of\s+the\s+following|explain\s+how|describe\s+how|how\s+does|why\s+does)\s+",
        "",
        cleaned.strip()
    )
    return " ".join(cleaned.split())


def are_questions_duplicate(q1: str, q2: str, threshold: float = 0.8) -> bool:
    """Check if two questions are duplicates via exact normalized text or high token Jaccard similarity."""
    n1 = normalize_question_for_dedup(q1)
    n2 = normalize_question_for_dedup(q2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    words1 = set(n1.split())
    words2 = set(n2.split())
    if not words1 or not words2:
        return False
    jaccard = len(words1 & words2) / len(words1 | words2)
    return jaccard >= threshold


def split_request_into_batches(
    target_count: int,
    type_counts: Dict[str, int],
    target_types: List[str],
    max_batch_size: int = LOCAL_MAX_QUESTIONS,
    max_supported_questions: int = MAX_SUPPORTED_QUESTIONS,
) -> List[Dict[str, Any]]:
    """
    Splits a larger quiz request into safe batches, each with count <= max_batch_size.
    Preserves exact requested question-type distribution across the batches.
    Enforces target_count <= max_supported_questions (default: 50).
    """
    if target_count < 1 or target_count > max_supported_questions:
        return []

    # 1. Expand items to generate based on requested type distribution
    items_to_generate: List[str] = []
    if type_counts:
        pools = {qt: cnt for qt, cnt in type_counts.items() if cnt > 0}
        while len(items_to_generate) < target_count and any(cnt > 0 for cnt in pools.values()):
            for qt in list(pools.keys()):
                if pools[qt] > 0 and len(items_to_generate) < target_count:
                    items_to_generate.append(qt)
                    pools[qt] -= 1

    type_idx = 0
    fallback_types = target_types or ["MCQ"]
    while len(items_to_generate) < target_count:
        items_to_generate.append(fallback_types[type_idx % len(fallback_types)])
        type_idx += 1
    items_to_generate = items_to_generate[:target_count]

    # 2. Slice into chunks of max_batch_size
    batches: List[Dict[str, Any]] = []
    for start_idx in range(0, len(items_to_generate), max_batch_size):
        chunk = items_to_generate[start_idx : start_idx + max_batch_size]
        chunk_type_counts: Dict[str, int] = {}
        for qt in chunk:
            chunk_type_counts[qt] = chunk_type_counts.get(qt, 0) + 1
        batches.append({
            "count": len(chunk),
            "type_counts": chunk_type_counts,
            "target_types": list(chunk_type_counts.keys()),
            "start_idx": start_idx + 1,
        })

    return batches


# ---------------------------------------------------------------------------
# Context Parsing & Passage Extraction
# ---------------------------------------------------------------------------

def parse_context_passages(pdf_context: str) -> List[Dict[str, Any]]:
    """
    Parse prioritized context string into structured passage objects.

    Extracts page number and section title from markers such as:
    === [Source: Page X | Section: Y] ===
    or section-only markers:
    === [Source: Section: Y] ===

    Falls back to paragraph-level splitting if no structured markers are found.
    """
    if not pdf_context or not pdf_context.strip():
        return []

    marker_pattern = re.compile(
        r"===\s*\[Source:\s*(?:Page\s+(\d+)\s*\|\s*Section:\s*([^\]]+)|Section:\s*([^\]]+)|Context)\]\s*===",
        re.IGNORECASE,
    )

    matches = list(marker_pattern.finditer(pdf_context))
    if matches:
        passages: List[Dict[str, Any]] = []
        for i, match in enumerate(matches):
            if match.group(1) is not None:
                try:
                    page_num = int(match.group(1))
                except (ValueError, TypeError):
                    page_num = None
                section_title = match.group(2).strip()
            elif match.group(3) is not None:
                page_num = None
                section_title = match.group(3).strip()
            else:
                page_num = None
                section_title = "General"

            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(pdf_context)
            passage_text = pdf_context[start_pos:end_pos].strip()
            if passage_text:
                passages.append({
                    "text": passage_text,
                    "page": page_num,
                    "section": section_title,
                })
        if passages:
            try:
                from pdf_processor import is_title_or_metadata_passage
                filtered = [
                    p for p in passages
                    if not is_title_or_metadata_passage(p["text"], p.get("page"))
                ]
                if filtered:
                    return filtered
            except ImportError:
                pass
            return passages

    # Fallback: split by double newlines or single paragraphs (honest None for unpaged raw text)
    raw_paragraphs = [p.strip() for p in pdf_context.split("\n\n") if len(p.strip()) > 20]
    if not raw_paragraphs and pdf_context.strip():
        raw_paragraphs = [pdf_context.strip()]

    result = [
        {"text": p, "page": None, "section": "General"}
        for p in raw_paragraphs if p
    ]
    try:
        from pdf_processor import is_title_or_metadata_passage
        filtered = [p for p in result if not is_title_or_metadata_passage(p["text"], p.get("page"))]
        if filtered:
            return filtered
    except ImportError:
        pass
    return result or [{"text": p, "page": None, "section": "General"} for p in raw_paragraphs if p]


# ---------------------------------------------------------------------------
# Full quiz generation
# ---------------------------------------------------------------------------

def generate_quiz_local(
    pdf_context: str,
    target_count: int,
    target_topic: str,
    target_diff: str,
    target_types: List[str],
    type_counts: Dict[str, int],
    adapter_path: Optional[str] = None,
    existing_questions: Optional[List[Dict[str, Any]]] = None,
    start_idx: int = 1,
    load_in_4bit: Optional[bool] = None,
    progress_callback: Optional[Any] = None,
    total_requested: Optional[int] = None,
    min_success_ratio: Optional[float] = None,
    user_prompt: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Generate a complete quiz batch via grounded local SFT inference.
    Enforces the single-batch safety limit (target_count <= LOCAL_MAX_QUESTIONS).

    Returns (quiz_dict, None) on success, or (None, error_message) on failure.
    """
    if target_count < 1:
        return None, "LOCAL_INVALID_REQUEST: target_count must be at least 1."
    if target_count > LOCAL_MAX_QUESTIONS:
        return None, (
            f"LOCAL_REQUEST_TOO_LARGE: Requested {target_count} questions, "
            f"but the local model limit is {LOCAL_MAX_QUESTIONS}."
        )
    if not target_types:
        return None, "LOCAL_INVALID_REQUEST: At least one question type is required."

    try:
        with perf_metrics.stage("model_load"):
            model, tokenizer = load_cached_peft_model(
                adapter_path=adapter_path,
                load_in_4bit=load_in_4bit,
            )
    except Exception as exc:
        return None, str(exc)

    # ── Build type distribution ───────────────────────────────────────────────
    items_to_generate: List[str] = []
    if type_counts:
        for qt, cnt in type_counts.items():
            items_to_generate.extend([qt] * cnt)

    type_idx = 0
    while len(items_to_generate) < target_count:
        items_to_generate.append(target_types[type_idx % len(target_types)])
        type_idx += 1
    items_to_generate = items_to_generate[:target_count]

    # ── Split PDF context into passages ───────────────────────────────────────
    passages = parse_context_passages(pdf_context)
    if not passages or not passages[0]["text"]:
        return None, (
            "LOCAL_EMPTY_CONTEXT: The extracted PDF text is empty or too short. "
            "Please upload a text-based PDF with enough content."
        )

    # ── Bloom level mapping ───────────────────────────────────────────────────
    bloom_map = {"Easy": "Remember", "Medium": "Apply", "Hard": "Analyze"}
    bloom = bloom_map.get(target_diff, "Understand")

    # ── Deduplication tracking ────────────────────────────────────────────────
    existing_texts: List[str] = []
    if existing_questions:
        for eq in existing_questions:
            q_txt = str(eq.get("question", "")).strip()
            if q_txt:
                existing_texts.append(q_txt)

    # ── Parallel micro-batch generation with sequential fallback ──────────────
    generated_questions: List[Dict[str, Any]] = []
    errors: List[str] = []
    overall_total = total_requested if total_requested is not None else target_count
    passage_questions: Dict[int, List[str]] = {}  # passage index -> accepted question stems
    self_check_on = _local_self_check_enabled()

    def _first_pass_candidate(raw_q, raw_err, meta):
        """Structural validation, dedup and source verification. Returns (q_json, last_err, verdict)."""
        if raw_q is None:
            return None, raw_err, None
        try:
            with perf_metrics.stage("validation"):
                validated = _validate_local_question(
                    raw_q, meta["qtype"], target_topic, target_diff, context=meta["passage_text"]
                )
                is_dup = any(are_questions_duplicate(validated["question"].strip(), ex) for ex in existing_texts)
        except ValueError as ve:
            return None, str(ve), None
        if is_dup:
            return None, "Duplicate question generated", None
        verdict = _source_verify(validated, meta["passage_text"])
        if verdict["status"] == "rejected":
            perf_metrics.incr("verification_rejections")
            return None, "Verification failed: " + ", ".join(verdict["reasons"]), verdict
        return validated, None, verdict

    for mb_start in range(0, len(items_to_generate), PARALLEL_MICRO_BATCH_SIZE):
        mb_chunk = items_to_generate[mb_start : mb_start + PARALLEL_MICRO_BATCH_SIZE]
        perf_metrics.incr("parallel_micro_batches")
        mb_specs = []
        mb_meta = []

        for offset, qtype in enumerate(mb_chunk):
            idx = mb_start + offset + 1
            item_overall_idx = (start_idx - 1) + idx
            # Distinct passages first (passages are MMR-ordered); reuse only when
            # more questions than passages are requested.
            passage_index = (idx - 1) % len(passages)
            passage_obj = passages[passage_index]
            passage_text = passage_obj["text"]
            if len(passage_text) > 1500:
                passage_text = passage_text[:1500]
            source_page = passage_obj.get("page")
            source_section = passage_obj.get("section", "General")
            source_document = passage_obj.get("doc_name")

            mb_specs.append({
                "context": passage_text,
                "topic": target_topic,
                "qtype": qtype,
                "difficulty": target_diff,
                "bloom_level": bloom,
                "avoid_questions": list(passage_questions.get(passage_index, [])) or None,
                "pedagogical_instructions": user_prompt,
            })
            mb_meta.append({
                "qtype": qtype,
                "passage_text": passage_text,
                "passage_index": passage_index,
                "source_page": source_page,
                "source_section": source_section,
                "source_document": source_document,
                "item_overall_idx": item_overall_idx,
            })

        # Notify progress for questions in this batch
        for m_item in mb_meta:
            _safe_progress_callback(
                progress_callback,
                m_item["item_overall_idx"],
                overall_total,
                f"Generating question {m_item['item_overall_idx']} of {overall_total} ({m_item['qtype']})...",
                stage="question",
                question_num=m_item["item_overall_idx"],
                total_questions=overall_total,
                qtype=m_item["qtype"],
            )

        # Attempt parallel generation for this micro-batch
        try:
            parallel_raw = generate_questions_local_parallel(
                mb_specs, model, tokenizer, temperature=0.4
            )
        except Exception as p_exc:
            parallel_raw = [(None, str(p_exc))] * len(mb_chunk)

        if not parallel_raw or len(parallel_raw) != len(mb_chunk):
            parallel_raw = [(None, "Shape mismatch")] * len(mb_chunk)

        # First pass: structural validation + source verification for the whole micro-batch,
        # then one batched model self-check over the surviving candidates.
        first_pass = [
            _first_pass_candidate(raw_q, raw_err, mb_meta[offset])
            for offset, (raw_q, raw_err) in enumerate(parallel_raw)
        ]
        if self_check_on:
            cand_offsets = [o for o, (q, _, _) in enumerate(first_pass) if q is not None]
            checks = self_check_answers_batch(
                [dict(first_pass[o][0], passage=mb_meta[o]["passage_text"]) for o in cand_offsets],
                model, tokenizer,
            ) if cand_offsets else []
            for o, agrees in zip(cand_offsets, checks):
                q, _, verdict = first_pass[o]
                if agrees is False:
                    perf_metrics.incr("self_check_rejections")
                    q, _, verdict = first_pass[o]
                    updated_verdict = dict(verdict or {}, status="unverified", reasons=(verdict.get("reasons", []) if verdict else []) + ["model_check_disagrees"], model_agrees=False)
                    first_pass[o] = (q, None, updated_verdict)
                else:
                    first_pass[o] = (q, None, dict(verdict or {}, model_agrees=agrees))

        # Process each question in the micro-batch (retrying failures)
        for offset, (raw_q, raw_err) in enumerate(parallel_raw):
            meta = mb_meta[offset]
            item_overall_idx = meta["item_overall_idx"]
            qtype = meta["qtype"]
            passage_text = meta["passage_text"]
            source_page = meta["source_page"]
            source_section = meta["source_section"]

            q_json, last_err, verdict = first_pass[offset]
            # Re-check duplicates against questions accepted earlier in this micro-batch
            if q_json is not None and any(
                are_questions_duplicate(q_json["question"].strip(), ex) for ex in existing_texts
            ):
                q_json, last_err, verdict = None, "Duplicate question generated", None
            if q_json is not None:
                _safe_progress_callback(
                    progress_callback,
                    item_overall_idx,
                    overall_total,
                    f"Question {item_overall_idx} validated.",
                    stage="validated",
                    question_num=item_overall_idx,
                    total_questions=overall_total,
                    qtype=qtype,
                )

            # If parallel output failed validation, duplicate check, verification or had an error:
            # Fallback to sequential retry with correction hints!
            if q_json is None:
                perf_metrics.incr("questions_needing_retry")
                perf_metrics.incr(f"first_pass_failure.{_failure_label(last_err)}")
                if verdict and verdict.get("reasons"):
                    import answer_verifier
                    correction_hint = answer_verifier.correction_hint(verdict["reasons"])
                else:
                    correction_hint = (
                        f"Your previous answer was rejected: {last_err}. "
                        "Generate a NEW, SPECIFIC question with real content from the context."
                    )
                perf_metrics.push_scope("retry")
                retry_t0 = time.perf_counter()
                for retry_idx in range(1, LOCAL_MAX_RETRIES + 1):
                    perf_metrics.incr("retry_attempts")
                    _safe_progress_callback(
                        progress_callback,
                        item_overall_idx,
                        overall_total,
                        f"Retrying question {item_overall_idx} of {overall_total} (attempt {retry_idx + 1})...",
                        stage="retry",
                        question_num=item_overall_idx,
                        total_questions=overall_total,
                        attempt=retry_idx + 1,
                        qtype=qtype,
                    )

                    retry_q, retry_err = generate_single_question_local(
                        context=passage_text,
                        topic=target_topic,
                        qtype=qtype,
                        difficulty=target_diff,
                        bloom_level=bloom,
                        model=model,
                        tokenizer=tokenizer,
                        correction=correction_hint,
                        avoid_questions=list(passage_questions.get(meta["passage_index"], [])) or None,
                        pedagogical_instructions=user_prompt,
                    )

                    if retry_q is not None:
                        try:
                            with perf_metrics.stage("validation"):
                                val_retry = _validate_local_question(
                                    retry_q, qtype, target_topic, target_diff, context=passage_text
                                )
                                c_text = val_retry["question"].strip()
                                is_dup = any(are_questions_duplicate(c_text, ex) for ex in existing_texts)
                            if is_dup:
                                last_err = "Duplicate question generated"
                                correction_hint = (
                                    f"Your previous question '{c_text[:50]}...' was already used. "
                                    "Generate a completely different question on another aspect of the passage."
                                )
                                perf_metrics.incr(f"retry_failure.{_failure_label(last_err)}")
                                continue
                            retry_verdict = _source_verify(val_retry, passage_text)
                            if retry_verdict["status"] != "rejected" and self_check_on:
                                agrees = self_check_answers_batch(
                                    [dict(val_retry, passage=passage_text)], model, tokenizer
                                )[0]
                                retry_verdict = dict(retry_verdict, model_agrees=agrees)
                                if agrees is False:
                                    perf_metrics.incr("self_check_rejections")
                                    retry_verdict = {"status": "rejected", "reasons": ["model_check_disagrees"]}
                            if retry_verdict["status"] == "rejected":
                                import answer_verifier
                                perf_metrics.incr("verification_rejections")
                                last_err = "Verification failed: " + ", ".join(retry_verdict["reasons"])
                                correction_hint = answer_verifier.correction_hint(retry_verdict["reasons"])
                                perf_metrics.incr(f"retry_failure.{_failure_label(last_err)}")
                                continue
                            verdict = retry_verdict
                            q_json = val_retry
                            _safe_progress_callback(
                                progress_callback,
                                item_overall_idx,
                                overall_total,
                                f"Question {item_overall_idx} validated.",
                                stage="validated",
                                question_num=item_overall_idx,
                                total_questions=overall_total,
                                qtype=qtype,
                            )
                            break
                        except ValueError as ve:
                            last_err = str(ve)
                            correction_hint = (
                                f"Your previous answer was rejected: {last_err}. "
                                "Generate a NEW, SPECIFIC question with real content from the context."
                            )
                    else:
                        last_err = retry_err
                        correction_hint = retry_err
                    if q_json is None:
                        perf_metrics.incr(f"retry_failure.{_failure_label(last_err)}")

                perf_metrics.pop_scope()
                perf_metrics.add_wall("retry_wall_s", time.perf_counter() - retry_t0)
                perf_metrics.incr("retry_recovered" if q_json is not None else "retry_exhausted")

            if q_json is not None:
                q_json["question_id"] = f"Q{item_overall_idx}"
                q_json["source_page"] = source_page
                q_json["source_section"] = source_section
                q_json["source_document"] = meta.get("source_document")
                q_json["source_passage_id"] = f"P{meta['passage_index'] + 1}"
                if verdict and verdict.get("status"):
                    import answer_verifier
                    if verdict.get("model_agrees") is False:
                        q_json["verification_status"] = "unverified"
                    else:
                        q_json["verification_status"] = answer_verifier.combine_status(
                            verdict["status"], verdict.get("model_agrees")
                        )
                    q_json["verification_notes"] = list(verdict.get("reasons") or [])
                    perf_metrics.incr(f"verification_status.{q_json['verification_status']}")
                existing_texts.append(q_json["question"].strip())
                passage_questions.setdefault(meta["passage_index"], []).append(q_json["question"].strip())
                generated_questions.append(q_json)
            else:
                errors.append(f"Question {item_overall_idx} ({qtype}): {last_err or 'Unknown generation error'}")
                _safe_progress_callback(
                    progress_callback,
                    item_overall_idx,
                    overall_total,
                    f"Question {item_overall_idx} failed after retries.",
                    stage="failed",
                    question_num=item_overall_idx,
                    total_questions=overall_total,
                    qtype=qtype,
                )

    # ── Result assembly ───────────────────────────────────────────────────────
    ratio = get_min_success_ratio(min_success_ratio)
    min_required = max(1, int(math.ceil(target_count * ratio)))

    if not generated_questions:
        err_msg = (
            f"Local model returned 0 of {target_count} requested questions. "
            f"Errors: {'; '.join(errors)}"
        )
        _safe_progress_callback(
            progress_callback,
            0,
            overall_total,
            err_msg,
            stage="error",
        )
        return None, err_msg

    if len(generated_questions) < min_required:
        err_msg = (
            f"Local model returned only {len(generated_questions)} of "
            f"{target_count} requested questions (below threshold of {min_required} required). "
            f"Errors: {'; '.join(errors)}"
        )
        _safe_progress_callback(
            progress_callback,
            len(generated_questions),
            overall_total,
            err_msg,
            stage="error",
        )
        return None, err_msg

    # Renumber generated questions cleanly (Q1, Q2, etc.) so question IDs remain contiguous
    for i, q in enumerate(generated_questions, start=start_idx):
        q["question_id"] = f"Q{i}"

    if total_requested is None:
        _safe_progress_callback(
            progress_callback,
            len(generated_questions),
            overall_total,
            f"Generated {len(generated_questions)} of {overall_total} questions.",
            stage="summary",
            succeeded=len(generated_questions),
            total_questions=overall_total,
        )

    quiz_dict = {
        "title": f"{target_topic} Assessment",
        "topic": target_topic,
        "difficulty": target_diff,
        "questions": generated_questions,
    }

    err_summary = None
    if len(generated_questions) < target_count:
        err_summary = (
            f"Partial generation: Produced {len(generated_questions)} of "
            f"{target_count} requested questions. "
            f"Errors: {'; '.join(errors)}"
        )

    return quiz_dict, err_summary


def generate_quiz_local_batched(
    pdf_context: str,
    target_count: int,
    target_topic: str,
    target_diff: str,
    target_types: List[str],
    type_counts: Dict[str, int],
    adapter_path: Optional[str] = None,
    progress_callback: Optional[Any] = None,
    max_batch_size: int = LOCAL_MAX_QUESTIONS,
    load_in_4bit: Optional[bool] = None,
    min_success_ratio: Optional[float] = None,
    exclude_questions: Optional[List[str]] = None,
    user_prompt: Optional[str] = None,
    enable_shortfall_recovery: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Orchestrates multi-batch quiz generation using the local fine-tuned model.
    Enforces per-batch safety limit (max_batch_size <= 8) while allowing users
    to request larger quizzes (e.g. 15 or 20 questions) without manual splitting.
    exclude_questions: question texts from earlier attempts; candidates duplicating them
    are rejected and regenerated by the existing dedup/retry path (never returned).
    """
    prior = [{"question": t} for t in (exclude_questions or []) if str(t).strip()]
    if target_count < 1:
        return None, "LOCAL_INVALID_REQUEST: target_count must be at least 1."
    if target_count > MAX_SUPPORTED_QUESTIONS:
        return None, (
            f"LOCAL_REQUEST_TOO_LARGE: Requested {target_count} questions exceeds "
            f"maximum supported limit of {MAX_SUPPORTED_QUESTIONS}."
        )
    if not target_types:
        return None, "LOCAL_INVALID_REQUEST: At least one question type is required."

    batches = split_request_into_batches(
        target_count=target_count,
        type_counts=type_counts,
        target_types=target_types,
        max_batch_size=max_batch_size,
    )

    if not batches:
        return None, "LOCAL_INVALID_REQUEST: No batches could be planned."

    all_questions: List[Dict[str, Any]] = []
    batch_errors: List[str] = []
    total_batches = len(batches)
    planned_start_idx = 1

    perf_metrics.set_meta(local_batches=len(batches))
    for b_idx, batch_plan in enumerate(batches, 1):
        b_count = batch_plan["count"]
        b_types = batch_plan["target_types"]
        b_type_counts = batch_plan["type_counts"]

        _safe_progress_callback(
            progress_callback,
            b_idx,
            total_batches,
            f"Generating batch {b_idx} of {total_batches} ({b_count} questions)...",
            stage="batch",
            batch_num=b_idx,
            total_batches=total_batches,
            batch_count=b_count,
        )

        # Execute single batch through generate_quiz_local with deduplication context
        batch_quiz, batch_err = generate_quiz_local(
            pdf_context=pdf_context,
            target_count=b_count,
            target_topic=target_topic,
            target_diff=target_diff,
            target_types=b_types,
            type_counts=b_type_counts,
            adapter_path=adapter_path,
            existing_questions=prior + all_questions,
            start_idx=planned_start_idx,
            load_in_4bit=load_in_4bit,
            progress_callback=progress_callback,
            total_requested=target_count,
            min_success_ratio=min_success_ratio,
            user_prompt=user_prompt,
        )

        planned_start_idx += b_count

        if batch_quiz and batch_quiz.get("questions"):
            all_questions.extend(batch_quiz["questions"])
        if batch_err:
            batch_errors.append(f"Batch {b_idx} of {total_batches}: {batch_err}")

    # ── Shortfall Recovery Loop (Part 4B) ───────────────────────────────────
    # If accepted questions fell short of target_count, attempt up to 2 targeted top-up passes
    if enable_shortfall_recovery:
        recovery_attempts = 0
        max_recovery = 2
        while len(all_questions) < target_count and recovery_attempts < max_recovery:
            recovery_attempts += 1
            shortfall = target_count - len(all_questions)
            rec_batch_size = min(shortfall, max_batch_size)

            _safe_progress_callback(
                progress_callback,
                len(all_questions),
                target_count,
                f"Recovering shortfall: generating {shortfall} remaining question(s)...",
                stage="recovery",
                batch_num=total_batches + recovery_attempts,
                total_batches=total_batches + max_recovery,
                batch_count=rec_batch_size,
            )

            # Distribute shortfall across target types
            rec_type_counts: Dict[str, int] = {}
            if type_counts:
                type_tallies: Dict[str, int] = {}
                for q in all_questions:
                    qt = q.get("question_type", "MCQ")
                    type_tallies[qt] = type_tallies.get(qt, 0) + 1
                for qt, wanted in type_counts.items():
                    curr = type_tallies.get(qt, 0)
                    if curr < wanted:
                        rec_type_counts[qt] = min(wanted - curr, rec_batch_size)

            rec_quiz, rec_err = generate_quiz_local(
                pdf_context=pdf_context,
                target_count=rec_batch_size,
                target_topic=target_topic,
                target_diff=target_diff,
                target_types=target_types,
                type_counts=rec_type_counts,
                adapter_path=adapter_path,
                existing_questions=prior + all_questions,
                start_idx=len(all_questions) + 1,
                load_in_4bit=load_in_4bit,
                progress_callback=progress_callback,
                total_requested=target_count,
                min_success_ratio=0.0,
                user_prompt=user_prompt,
            )
            if rec_quiz and rec_quiz.get("questions"):
                all_questions.extend(rec_quiz["questions"])
            else:
                if rec_err:
                    batch_errors.append(f"Recovery attempt {recovery_attempts}: {rec_err}")
                break

    ratio = get_min_success_ratio(min_success_ratio)
    min_required = max(1, int(math.ceil(target_count * ratio)))

    if not all_questions:
        return None, f"Local model quiz generation failed for all batches: {'; '.join(batch_errors)}"

    if len(all_questions) < min_required:
        return None, (
            f"Local model generated only {len(all_questions)} of {target_count} "
            f"requested questions (below threshold of {min_required} required). "
            f"Errors: {'; '.join(batch_errors)}"
        )

    # Renumber all accumulated questions sequentially: Q1, Q2, ..., QN
    for i, q in enumerate(all_questions, 1):
        q["question_id"] = f"Q{i}"

    quiz_dict = {
        "title": f"{target_topic} Assessment",
        "topic": target_topic,
        "difficulty": target_diff,
        "questions": all_questions,
    }

    err_summary = None
    if len(all_questions) < target_count:
        err_summary = (
            f"Partial generation: Produced {len(all_questions)} of {target_count} requested questions. "
            f"Errors: {'; '.join(batch_errors)}"
        )

    return quiz_dict, err_summary
