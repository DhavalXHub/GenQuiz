"""
quiz_generator.py - Prompt Parsing, LLM Grounding, and Output Validation for GenQuiz.

Features:
- Precise parsing of natural language prompt instructions (count, types, type breakdown, difficulty, topic)
- Prevents substring collisions (e.g. 'medium difficulty' is correctly parsed as Medium, not Hard)
- Document grounding with topic-aware passage prioritization via PyMuPDF
- Dataset integration: retrieves relevant seed examples as in-context style/format guides
- Strict mode separation: live generation requires valid credentials; demo mode is explicit and transparent
- Topic-aligned Demo Mode: selects verified questions matching requested topic and question types
- Pydantic schema validation for generated question outputs
"""

import re
import time
from typing import List, Dict, Any, Optional, Tuple, Set
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from dataset import DatasetManager
from llm_service import LLMService
from pdf_processor import prioritize_topic_passages, check_topic_in_text
import perf_metrics


class TopicMismatchError(ValueError):
    """
    Raised when the requested topic is completely unsupported by the uploaded PDF.
    Prevents silent substitution of unrelated topics and protects question grounding.
    """
    def __init__(self, topic: str, warning: str):
        super().__init__(warning)
        self.topic = topic
        self.warning = warning


MAX_SUPPORTED_QUESTIONS = 50

# Generic option placeholders that must be rejected
_GENERIC_MCQ_OPTIONS_SET = frozenset([
    "first", "second", "third", "fourth",
    "option a", "option b", "option c", "option d",
    "choice a", "choice b", "choice c", "choice d",
    "<option>", "...", "…", "none", "n/a", ""
])

# Known cross-domain collision dictionaries to catch hallucinated answer keys
_CROSS_DOMAIN_PAIRS = [
    # (Domain A keywords, Domain B keywords, Domain A name, Domain B name)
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


def validate_question_answer_alignment(
    question: str,
    correct_answer: str,
    qtype: str,
    options: Optional[Dict[str, str]] = None,
    explanation: str = "",
    context: Optional[str] = None
) -> None:
    """
    Validates structural and semantic alignment between a question and its expected answer.

    Raises ValueError when:
    - Question or answer is empty or a placeholder.
    - MCQ options are invalid, generic, duplicated, or correct_answer is not in A, B, C, D.
    - True/False answer is not 'True' or 'False'.
    - Short Answer:
      * Question and answer exhibit an unambiguous domain contradiction (e.g., cybercrime
        question paired with a transformer positional encoding answer).
      * When context is provided: the answer introduces substantive technical concepts that
        appear neither in the question nor anywhere in the source passage context.
    """
    q_clean = str(question).strip()
    a_clean = str(correct_answer).strip()

    if not q_clean or len(q_clean) < 10:
        raise ValueError(f"Question text is too short or empty: '{q_clean}'")

    if not a_clean:
        raise ValueError("Correct answer cannot be empty.")

    # 1. MCQ Validation
    if qtype == "MCQ":
        if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
            raise ValueError("MCQ options must be a dictionary with exactly keys 'A', 'B', 'C', and 'D'.")
        
        # Check for generic/placeholder options
        for key in ("A", "B", "C", "D"):
            opt_val = str(options.get(key, "")).strip().lower()
            if opt_val in _GENERIC_MCQ_OPTIONS_SET or (len(opt_val) < 2 and not opt_val.isalnum()):
                raise ValueError(f"MCQ option {key} is a generic placeholder: '{options.get(key)}'")

        # Ensure all 4 options are distinct
        distinct_vals = {str(options[k]).strip().lower() for k in ("A", "B", "C", "D")}
        if len(distinct_vals) < 4:
            raise ValueError("MCQ options must be distinct; duplicate options found.")

        # Ensure correct_answer is one of A, B, C, D
        if a_clean.upper() not in {"A", "B", "C", "D"}:
            raise ValueError(f"MCQ correct_answer must be one of A, B, C, or D; got '{a_clean}'.")

    # 2. True/False Validation
    elif qtype == "True/False":
        if a_clean.lower() not in {"true", "false"}:
            raise ValueError(f"True/False correct_answer must be 'True' or 'False'; got '{a_clean}'.")

    # 3. Short Answer Validation
    elif qtype == "Short Answer":
        if len(a_clean) < 2 or a_clean.lower() in {"...", "…", "none", "n/a", "placeholder"}:
            raise ValueError(f"Short answer expected answer is too short or placeholder: '{a_clean}'")

        q_lower = q_clean.lower()
        a_lower = a_clean.lower()

        # Check for cross-domain collision
        for dom_a_keys, dom_b_keys, dom_a_name, dom_b_name in _CROSS_DOMAIN_PAIRS:
            q_in_a = any(k in q_lower for k in dom_a_keys)
            q_in_b = any(k in q_lower for k in dom_b_keys)
            a_in_a = any(k in a_lower for k in dom_a_keys)
            a_in_b = any(k in a_lower for k in dom_b_keys)

            if q_in_a and not q_in_b and a_in_b and not a_in_a:
                raise ValueError(
                    f"Question-answer domain mismatch detected: Question discusses {dom_a_name} "
                    f"('{q_clean[:60]}...'), but expected answer discusses {dom_b_name} ('{a_clean[:60]}...')."
                )
            if q_in_b and not q_in_a and a_in_a and not a_in_b:
                raise ValueError(
                    f"Question-answer domain mismatch detected: Question discusses {dom_b_name} "
                    f"('{q_clean[:60]}...'), but expected answer discusses {dom_a_name} ('{a_clean[:60]}...')."
                )

        # Grounding check against context when context is provided
        if context:
            ctx_lower = str(context).lower()
            # Extract substantive content tokens from answer (>= 4 chars, not common stop words)
            stop = {"that", "this", "with", "from", "have", "were", "what", "which", "will", "when", "does", "been", "into", "more"}
            a_words = [w for w in re.findall(r"\b[a-zA-Z]{4,}\b", a_lower) if w not in stop]
            if len(a_words) >= 2:
                # At least one substantive token must be found in question or context
                has_overlap = any(w in q_lower or w in ctx_lower for w in a_words)
                if not has_overlap:
                    raise ValueError(
                        f"Ungrounded answer: Expected answer '{a_clean}' has no conceptual overlap "
                        f"with either the question ('{q_clean[:50]}...') or the source context."
                    )


def extract_valid_source_markers(context_text: str) -> List[Dict[str, Any]]:
    """
    Extracts all valid (page, section) markers actually present in the context text.
    Matches:
      === [Source: Page X | Section: Y] ===
      === [Source: Section: Y] ===
    """
    if not context_text:
        return []
    pattern = re.compile(
        r"===\s*\[Source:\s*(?:Page\s+(\d+)\s*\|\s*Section:\s*([^\]]+)|Section:\s*([^\]]+))\]\s*===",
        re.IGNORECASE,
    )
    markers = []
    for match in pattern.finditer(context_text):
        if match.group(1) is not None:
            try:
                page_num = int(match.group(1))
                section_name = match.group(2).strip()
                markers.append({"page": page_num, "section": section_name})
            except (ValueError, TypeError):
                continue
        elif match.group(3) is not None:
            section_name = match.group(3).strip()
            markers.append({"page": None, "section": section_name})
    return markers


def validate_and_clean_provenance(
    raw_page: Any,
    raw_section: Any,
    valid_markers: List[Dict[str, Any]],
) -> Tuple[Optional[int], Optional[str]]:
    """
    Validates model-reported source page and section against the actual
    source markers provided in the context request.

    Rules:
    - Never invent page numbers or section names.
    - If valid_markers is empty: returns (None, None).
    - If raw_page is provided:
        * Must be convertable to positive integer.
        * Page must exist in valid_markers.
        * If raw_section is provided, it must match an actual section marker on that page.
          If it does NOT match, returns (None, None) (never replace with single-marker section).
        * If raw_section is omitted (None or empty), returns (page_int, None) (never invent a section).
    - If raw_page is None (unpaged document):
        * If raw_section is provided and matches a section-only marker (page is None),
          returns (None, matched_section).
        * Otherwise returns (None, None).
    - If reliable attribution cannot be established, returns (None, None).
    - Note: Model-reported provenance indicates source reference alignment, NOT factual correctness proof.
    """
    if not valid_markers:
        return None, None

    cleaned_sec = str(raw_section).strip() if raw_section is not None else ""

    # Case 1: raw_page is provided
    if raw_page is not None:
        try:
            page_int = int(raw_page)
        except (ValueError, TypeError):
            return None, None

        if page_int < 1:
            return None, None

        page_markers = [m for m in valid_markers if m.get("page") == page_int]
        if not page_markers:
            # Nonexistent page number
            return None, None

        if cleaned_sec:
            # Section was explicitly provided: MUST match an actual section marker on this page
            c_low = cleaned_sec.lower()
            matched = next(
                (m for m in page_markers if c_low in m["section"].lower() or m["section"].lower() in c_low),
                None,
            )
            if matched:
                return page_int, matched["section"]
            # Explicit section did NOT match -> MUST reject (never substitute with another section!)
            return None, None

        # Section was omitted/None: retain verified page without inventing a section
        return page_int, None

    # Case 2: raw_page is None (e.g. unpaged document with section-only markers)
    if cleaned_sec:
        section_only_markers = [m for m in valid_markers if m.get("page") is None]
        c_low = cleaned_sec.lower()
        matched = next(
            (m for m in section_only_markers if c_low in m["section"].lower() or m["section"].lower() in c_low),
            None,
        )
        if matched:
            return None, matched["section"]

    return None, None


class QuestionOption(BaseModel):
    A: str
    B: str
    C: str
    D: str


class GeneratedQuestion(BaseModel):
    question_id: str
    question: str
    question_type: str  # MCQ, True/False, Short Answer
    options: Optional[Dict[str, str]] = None
    correct_answer: str
    explanation: str
    topic: str
    difficulty: str
    is_saved_dataset: bool = False
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    # Internal grounding / verification metadata (see answer_verifier)
    source_passage_id: Optional[str] = None
    evidence: Optional[str] = None
    verification_status: Optional[str] = None
    verification_notes: List[str] = []

    @field_validator("question_type")
    def validate_type(cls, v):
        allowed = {"MCQ", "True/False", "Short Answer"}
        if v not in allowed:
            if "mcq" in v.lower() or "choice" in v.lower():
                return "MCQ"
            if "true" in v.lower() or "false" in v.lower():
                return "True/False"
            return "Short Answer"
        return v

    @field_validator("question")
    def validate_question_not_placeholder(cls, v):
        """Reject placeholder question text such as '...', 'None', or empty strings."""
        stripped = str(v).strip()
        placeholder_values = {"...", "…", "<question>", "none", "n/a", ""}
        if stripped.lower() in placeholder_values:
            raise ValueError(
                f"Question text '{stripped}' is a placeholder. "
                "A real, specific question grounded in the source is required."
            )
        if len(stripped) < 10:
            raise ValueError(
                f"Question text is too short ({len(stripped)} chars): '{stripped}'. "
                "A meaningful question of at least 10 characters is required."
            )
        return stripped


class GeneratedQuiz(BaseModel):
    title: str
    topic: str
    difficulty: str
    questions: List[GeneratedQuestion]
    source_grounding: str
    dataset_example_ids: List[str] = []
    is_demo_mode: bool = False
    generation_note: Optional[str] = None
    topic_warning: Optional[str] = None
    validation_notes: List[str] = []
    selected_sections: List[str] = []
    topic_coverage: Dict[str, Any] = {}
    missing_topics: List[str] = []


def format_question_source_label(source_page: Any, source_section: Any) -> Optional[str]:
    """
    Format honest question-level provenance tag for display.
    - Verified page and section: 'Page 3 · Multi-Head Attention'
    - Section only: 'Section · Attention Mechanism'
    - No verified provenance: None (never displays Page None or fabricated labels)
    """
    has_page = source_page is not None
    raw_sec = source_section
    has_sec = bool(
        raw_sec
        and str(raw_sec).strip()
        and str(raw_sec).strip().lower() not in {"general", "general overview", "context"}
    )

    if has_page and has_sec:
        return f"Page {source_page} · {str(raw_sec).strip()}"
    elif has_page:
        return f"Page {source_page}"
    elif has_sec:
        return f"Section · {str(raw_sec).strip()}"
    return None


def extract_grounding_summary_data(quiz: GeneratedQuiz) -> Dict[str, Any]:
    """
    Extract structured document grounding & coverage summary data from a GeneratedQuiz.
    Guarantees safe handling of missing metadata for PDF, unpaged raw text, and demo mode.
    """
    notice = "Source references indicate document alignment, not proof that a generated question or answer is factually correct."

    # Selected document sections
    sections = [str(s).strip() for s in getattr(quiz, "selected_sections", []) if str(s).strip()]

    # Verified source pages
    verified_pages = sorted(list(dict.fromkeys(
        q.source_page for q in getattr(quiz, "questions", [])
        if getattr(q, "source_page", None) is not None
    )))

    # Source page presentation label
    if verified_pages:
        page_summary = ", ".join(f"Page {p}" for p in verified_pages)
    elif any(getattr(q, "source_section", None) for q in getattr(quiz, "questions", [])):
        page_summary = "Unpaged source document (sections tracked without physical page numbers)"
    elif getattr(quiz, "is_demo_mode", False):
        page_summary = "Not applicable (Demo Mode / prewritten dataset)"
    else:
        page_summary = "Not available"

    # Coverage items
    coverage_items = []
    raw_coverage = getattr(quiz, "topic_coverage", {})
    if raw_coverage and isinstance(raw_coverage, dict):
        for sub, info in raw_coverage.items():
            if isinstance(info, dict):
                st_raw = str(info.get("status", "MODERATE")).upper()
                if st_raw == "STRONG":
                    badge = "Strong"
                elif st_raw == "MODERATE":
                    badge = "Moderate"
                else:
                    badge = "Insufficient"
                coverage_items.append({
                    "topic": sub,
                    "status": badge,
                    "match_count": info.get("match_count", 0),
                    "matching_pages": info.get("matching_pages", []),
                })

    missing_topics = list(getattr(quiz, "missing_topics", []))

    if getattr(quiz, "is_demo_mode", False):
        context_method = (
            "Questions were retrieved from the verified 50-item academic seed dataset (`genquiz_dataset.csv`) "
            "matching requested topics and types without digital PDF extraction."
        )
    else:
        context_method = (
            "GenQuiz extracts text via PyMuPDF, segments passages at sentence/heading boundaries, "
            "scores multi-factor BM25 relevance (with heading bonuses and technical phrase matching), "
            "and applies Maximal Marginal Relevance (MMR) to maximize cross-section coverage while penalizing redundant passages."
        )

    return {
        "notice": notice,
        "selected_sections": sections,
        "verified_pages": verified_pages,
        "page_summary": page_summary,
        "coverage_items": coverage_items,
        "missing_topics": missing_topics,
        "context_method": context_method,
        "is_demo_mode": getattr(quiz, "is_demo_mode", False),
    }


def parse_user_prompt(prompt_text: str) -> Dict[str, Any]:
    """
    Parses natural language user instructions and returns structured parameters
    with robust defaults.
    
    Example:
    'Generate 5 questions about Transformers. Include 3 MCQs and 2 short-answer questions.
     Use medium difficulty and provide correct answers and explanations.'
    """
    cleaned = prompt_text.lower()
    defaults_applied = []

    # 1. Difficulty: Use word boundary regex to avoid substring collisions
    # (e.g. 'difficult' inside 'difficulty' must NOT match 'medium difficulty')
    if re.search(r"\b(medium|intermediate|moderate)\b", cleaned):
        difficulty = "Medium"
    elif re.search(r"\b(easy|beginner|basic)\b", cleaned):
        difficulty = "Easy"
    elif re.search(r"\b(hard|difficult|advanced|complex)\b", cleaned):
        difficulty = "Hard"
    else:
        difficulty = "Medium"
        defaults_applied.append("difficulty=Medium")

    # 2. Total Question Count
    count = 5
    count_match = re.search(r"\b(\d{1,3})\s*(?:questions|items|queries|qs)\b", cleaned)
    if count_match:
        count = int(count_match.group(1))
    else:
        gen_match = re.search(r"(?:generate|create|make|give me)\s+(\d{1,3})\b", cleaned)
        if gen_match:
            count = int(gen_match.group(1))
        else:
            defaults_applied.append("count=5")

    # 3. Question Types and Specific Count Breakdowns
    type_counts: Dict[str, int] = {}
    question_types: List[str] = []

    # Detect MCQs
    m_mcq = re.search(r"(\d{1,3})\s*(?:mcq|multiple[\s-]*choice)", cleaned)
    if m_mcq:
        type_counts["MCQ"] = int(m_mcq.group(1))
        question_types.append("MCQ")
    elif "mcq" in cleaned or "multiple choice" in cleaned or "multiple-choice" in cleaned:
        question_types.append("MCQ")

    # Detect Short Answer
    m_sa = re.search(r"(\d{1,3})\s*(?:short[\s-]*answer|short)", cleaned)
    if m_sa:
        type_counts["Short Answer"] = int(m_sa.group(1))
        if "Short Answer" not in question_types:
            question_types.append("Short Answer")
    elif "short answer" in cleaned or "short-answer" in cleaned or "one word" in cleaned:
        if "Short Answer" not in question_types:
            question_types.append("Short Answer")

    # Detect True/False
    m_tf = re.search(r"(\d{1,3})\s*(?:true[\s/]*false|t/f|boolean)", cleaned)
    if m_tf:
        type_counts["True/False"] = int(m_tf.group(1))
        if "True/False" not in question_types:
            question_types.append("True/False")
    elif "true/false" in cleaned or "true false" in cleaned or "t/f" in cleaned or "boolean" in cleaned:
        if "True/False" not in question_types:
            question_types.append("True/False")

    # If explicit type counts are specified, harmonize total count
    if type_counts:
        sum_types = sum(type_counts.values())
        if sum_types > count or "count=5" in defaults_applied:
            count = sum_types

    if not question_types:
        question_types = ["MCQ", "True/False", "Short Answer"]
        defaults_applied.append("question_types=Mixed(MCQ, True/False, Short Answer)")

    # 4. Target Topic Extraction
    topic = "General PDF Content"
    topic_match = re.search(
        r"(?:about|on|regarding|covering|topic of|focus on)\s+([a-zA-Z0-9\s,-]+?)(?:\.|\n|include|using|with|and|,|from|$)",
        prompt_text,
        re.IGNORECASE
    )
    if topic_match:
        extracted = topic_match.group(1).strip()
        # Clean phrases like 'from this pdf', 'in this document'
        extracted = re.sub(r"\b(from this pdf|from pdf|in this pdf|in this document|based on this pdf)\b", "", extracted, flags=re.IGNORECASE).strip()
        if len(extracted) >= 2 and len(extracted) < 50:
            topic = extracted
    else:
        defaults_applied.append("topic=Extracted PDF Subject")

    # 5. Conceptual vs Practical Emphasis
    emphasis = "Conceptual Understanding"
    if "practical" in cleaned or "coding" in cleaned or "implementation" in cleaned:
        emphasis = "Practical & Implementation"
    elif "conceptual" in cleaned or "theory" in cleaned or "fundamentals" in cleaned:
        emphasis = "Conceptual Understanding"

    return {
        "count": count,
        "difficulty": difficulty,
        "question_types": question_types,
        "type_counts": type_counts,
        "topic": topic,
        "emphasis": emphasis,
        "defaults_applied": defaults_applied,
        "original_prompt": prompt_text
    }


class QuizGenerator:
    """Orchestrates PDF grounding, dataset in-context examples, and LLM quiz generation."""

    def __init__(self, dataset_manager: DatasetManager, llm_service: LLMService):
        self.dataset_manager = dataset_manager
        self.llm_service = llm_service

    def build_system_prompt(self, few_shot_examples: List[Dict[str, Any]]) -> str:
        """Constructs an authoritative system prompt containing dataset examples for formatting."""
        examples_str = ""
        for i, ex in enumerate(few_shot_examples, 1):
            examples_str += f"\n--- Example {i} ({ex['question_type']} - {ex['topic']}) ---\n"
            examples_str += f"Question: {ex['question']}\n"
            if ex.get("options"):
                examples_str += f"Options: {ex['options']}\n"
            examples_str += f"Correct Answer: {ex['correct_answer']}\n"
            examples_str += f"Explanation: {ex['explanation']}\n"
            examples_str += f"Difficulty: {ex['difficulty']}\n"

        system_prompt = (
            "You are GenQuiz, an expert academic Generative AI quiz generation and assessment system.\n"
            "Your task is to create high-quality, pedagogically sound assessment questions.\n\n"
            "CRITICAL CONSTRAINTS:\n"
            "1. GROUNDING: All questions, answers, and explanations MUST be strictly grounded in the provided PDF excerpt. Do not fabricate facts.\n"
            "2. DATASET IN-CONTEXT EXAMPLES: The examples below illustrate the required formatting, clarity, and depth ONLY. "
            "Do NOT copy example questions, answers, or explanations. Formulate brand new questions and correct answers based solely on the uploaded PDF.\n"
            "3. QUESTION-ANSWER COHERENCE: The correct_answer MUST specifically address the question asked. Never combine a question from the PDF with an answer from a different domain or example.\n"
            "4. PROVENANCE ATTRIBUTION: The context contains passage markers like '=== [Source: Page X | Section: Y] ===' or '=== [Source: Section: Y] ==='. "
            "For each question, specify the exact 'source_page' (integer or null if unpaged) and 'source_section' (string) matching the marker where the supporting evidence is located. "
            "If no page number is present in the marker, set source_page to null. If no marker is present or the attribution is uncertain, set both fields to null. Never invent or hallucinate page numbers.\n"
            "5. EVIDENCE: Each question must test one fact stated explicitly in the PDF excerpt. Copy the supporting sentence "
            "word for word into 'evidence'. Exactly one option may be correct; the other options must be clearly wrong according to the excerpt.\n"
            "6. STRUCTURED JSON OUTPUT: You MUST return a single valid JSON object strictly matching this schema:\n"
            "{\n"
            '  "title": "Quiz Title",\n'
            '  "topic": "Topic Name",\n'
            '  "difficulty": "Easy|Medium|Hard",\n'
            '  "questions": [\n'
            '    {\n'
            '      "question_id": "Q1",\n'
            '      "question": "Clear question text?",\n'
            '      "question_type": "MCQ" | "True/False" | "Short Answer",\n'
            '      "options": {"A": "...", "B": "...", "C": "...", "D": "..."} (Required for MCQ; null for others),\n'
            '      "correct_answer": "Option letter or exact short answer",\n'
            '      "explanation": "Clear educational explanation referencing the source context",\n'
            '      "topic": "Subtopic or chapter name",\n'
            '      "difficulty": "Easy" | "Medium" | "Hard",\n'
            '      "source_page": 1,\n'
            '      "source_section": "Exact section name from marker or null",\n'
            '      "evidence": "Exact sentence copied from the PDF excerpt that supports the correct answer"\n'
            '    }\n'
            '  ]\n'
            "}\n\n"
            f"REFERENCE EXAMPLES FROM GENQUIZ VERIFIED DATASET:\n{examples_str}\n"
        )
        return system_prompt

    def generate_quiz(
        self,
        pdf_text_or_dict: Any,
        user_prompt: str,
        force_demo: bool = False,
        progress_callback: Optional[Any] = None,
        exclude_questions: Optional[List[str]] = None,
    ) -> GeneratedQuiz:
        """
        Instrumented entry point: records per-stage timings (see perf_metrics)
        around the unchanged generation pipeline in `_generate_quiz_impl`.
        The report is available afterwards via `perf_metrics.last_report()`.
        exclude_questions: question texts from earlier attempts that must not be repeated
        (enforced by the existing duplicate checks; used by adaptive practice).
        """
        # Defensive lookups: instrumentation must never break generation
        provider = "demo" if force_demo else getattr(self.llm_service, "provider", None)
        model_name = "Prewritten Verified Dataset" if force_demo else getattr(self.llm_service, "model", None)
        model_state = perf_metrics.model_state()
        with perf_metrics.record_generation(
            provider=provider,
            model=model_name,
            model_loaded_before_run=model_state["loaded_in_process"] if provider == "local" else None,
        ):
            quiz = self._generate_quiz_impl(
                pdf_text_or_dict,
                user_prompt,
                force_demo=force_demo,
                progress_callback=progress_callback,
                exclude_questions=exclude_questions,
            )
            perf_metrics.set_meta(delivered_count=len(quiz.questions))
            return quiz

    def _generate_quiz_impl(
        self,
        pdf_text_or_dict: Any,
        user_prompt: str,
        force_demo: bool = False,
        progress_callback: Optional[Any] = None,
        exclude_questions: Optional[List[str]] = None,
    ) -> GeneratedQuiz:
        """
        Main generation pipeline:
        1. Parse user prompt
        2. Prioritize relevant passages from PDF
        3. Retrieve matched few-shot exemplars from CSV dataset
        4. In live mode, call LLM; in demo mode, retrieve topic-matched dataset items
        5. Validate structured schema with Pydantic
        """
        parsed_params = parse_user_prompt(user_prompt)
        target_topic = parsed_params["topic"]
        target_types = parsed_params["question_types"]
        type_counts = parsed_params.get("type_counts", {})
        target_diff = parsed_params["difficulty"]
        target_count = parsed_params["count"]
        perf_metrics.set_meta(
            requested_count=target_count,
            requested_types=list(type_counts.keys()) or list(target_types),
            difficulty=target_diff,
        )

        # Enforce question count limit (1 <= target_count <= MAX_SUPPORTED_QUESTIONS)
        if target_count < 1:
            raise ValueError("INVALID_REQUEST: target_count must be at least 1.")
        if target_count > MAX_SUPPORTED_QUESTIONS:
            raise ValueError(
                f"REQUEST_TOO_LARGE: Requested {target_count} questions exceeds "
                f"maximum supported limit of {MAX_SUPPORTED_QUESTIONS}."
            )

        # Explicit Demo Mode check
        if force_demo:
            few_shot_examples = self.dataset_manager.get_few_shot_examples(
                target_topic=target_topic if target_topic != "General PDF Content" else None,
                target_types=target_types,
                target_difficulty=target_diff,
                limit=3
            )
            example_ids = [ex["question_id"] for ex in few_shot_examples]
            return self._generate_demo_quiz(parsed_params, example_ids, None, progress_callback=progress_callback)

        # If live mode requested but no API key configured (or no local adapter), raise clear error
        if not self.llm_service.has_active_credentials():
            if self.llm_service.provider == "local":
                from local_model_service import get_adapter_status
                status = get_adapter_status()
                raise RuntimeError(
                    f"LORA_ADAPTER_NOT_FOUND: The fine-tuned LoRA adapter was not found at '{status['adapter_path']}'. "
                    "Please train the model using 'GenQuiz_FineTuning.ipynb' in Google Colab (free T4 GPU), "
                    f"download 'genquiz_lora_adapter.zip', and extract it to '{status['adapter_path']}/'. "
                    "Alternatively, select Groq, OpenAI, or Demo Mode in the sidebar."
                )
            raise RuntimeError(
                "NO_API_KEY: Live LLM generation was requested, but no valid API key (GROQ_API_KEY or OPENAI_API_KEY) "
                "was found in .env or the UI input. Please enter an API key in the sidebar, or select 'Demo Mode' "
                "to evaluate with verified dataset records."
            )

        # Prioritize passages from PDF: normalize dictionary or single honest raw string unit
        topic_warning = None
        selected_sections: List[str] = []
        topic_coverage: Dict[str, Any] = {}
        missing_topics: List[str] = []

        if isinstance(pdf_text_or_dict, dict) and "page_texts" in pdf_text_or_dict:
            doc_to_process = pdf_text_or_dict
        else:
            raw_text = str(pdf_text_or_dict) if pdf_text_or_dict is not None else ""
            doc_to_process = {
                "page_texts": {1: raw_text},
                "total_pages": 1,
                "text": raw_text,
                "is_valid": bool(raw_text.strip()),
                "has_page_numbers": False,
            }

        with perf_metrics.stage("passage_retrieval"):
            prioritized_info = prioritize_topic_passages(
                doc_to_process,
                target_topic,
                qtype=target_types[0] if target_types else None,
                difficulty=target_diff,
            )
        if not prioritized_info["has_topic_match"]:
            raise TopicMismatchError(
                topic=target_topic,
                warning=prioritized_info["warning"]
            )
        pdf_context_text = prioritized_info["prioritized_text"]
        topic_warning = prioritized_info.get("warning")
        selected_sections = prioritized_info.get("selected_sections", [])
        topic_coverage = prioritized_info.get("topic_coverage", {})
        missing_topics = prioritized_info.get("missing_topics", [])

        # Retrieve relevant dataset exemplars (strictly matching topic/type)
        with perf_metrics.stage("few_shot_selection"):
            few_shot_examples = self.dataset_manager.get_few_shot_examples(
                target_topic=target_topic if target_topic != "General PDF Content" else None,
                target_types=target_types,
                target_difficulty=target_diff,
                limit=3
            )
        example_ids = [ex["question_id"] for ex in few_shot_examples]

        # Generate via Local Fine-Tuned Model or Cloud LLM
        partial_delivery_note = None
        if self.llm_service.provider == "local":
            from local_model_service import generate_quiz_local_batched, get_adapter_status
            status = get_adapter_status()
            # Exclusions are passed only when present, keeping the original call unchanged otherwise
            local_kwargs = {"exclude_questions": exclude_questions} if exclude_questions else {}
            parsed_json, error_msg = generate_quiz_local_batched(
                **local_kwargs,
                pdf_context=pdf_context_text,
                target_count=target_count,
                target_topic=target_topic,
                target_diff=target_diff,
                target_types=target_types,
                type_counts=type_counts,
                adapter_path=status["adapter_path"],
                progress_callback=progress_callback,
            )
            if not parsed_json:
                raise RuntimeError(f"Fine-Tuned Local Model quiz generation failed: {error_msg}")
            if error_msg:
                partial_delivery_note = error_msg
        else:
            # Build prompt instructions for Cloud LLM
            type_breakdown_str = ""
            if type_counts:
                breakdown_parts = [f"{cnt} {qtype}" for qtype, cnt in type_counts.items()]
                type_breakdown_str = f"Specific type breakdown required: {', '.join(breakdown_parts)}."

            system_prompt = self.build_system_prompt(few_shot_examples)
            user_message = (
                f"USER INSTRUCTIONS:\n{user_prompt}\n\n"
                f"PARSED REQUIREMENTS:\n"
                f"- Total Questions: {target_count}\n"
                f"- Topic Focus: {target_topic}\n"
                f"- Difficulty Level: {target_diff}\n"
                f"- Question Types: {', '.join(target_types)}\n"
                f"{type_breakdown_str}\n"
                f"- Pedagogical Emphasis: {parsed_params['emphasis']}\n\n"
                f"AUTHORITATIVE PDF CONTENT:\n{pdf_context_text}\n\n"
                f"Generate exactly {target_count} questions based strictly on the above PDF excerpt. Return valid JSON only."
            )
            if exclude_questions:
                user_message += "\n\nDo not repeat or rephrase these previously asked questions:\n" + "\n".join(
                    f"- {t}" for t in exclude_questions[:30]
                )

            if progress_callback:
                from local_model_service import _safe_progress_callback
                _safe_progress_callback(
                    progress_callback,
                    1,
                    1,
                    f"Requesting {target_count} questions from {self.llm_service.provider.upper()} ({self.llm_service.model})...",
                    stage="generating",
                    provider=self.llm_service.provider,
                    total_questions=target_count,
                )

            calculated_tokens = max(3500, target_count * 350)
            parsed_json, error_msg = self.llm_service.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_message,
                temperature=0.25,
                max_tokens=calculated_tokens
            )

            if progress_callback:
                from local_model_service import _safe_progress_callback
                _safe_progress_callback(
                    progress_callback,
                    1,
                    1,
                    "Validating structured response against schema and source context...",
                    stage="validating",
                    provider=self.llm_service.provider,
                    total_questions=target_count,
                )

            if error_msg or not parsed_json:
                raise RuntimeError(f"Live LLM quiz generation failed: {error_msg}")

        # Validate with Pydantic and enforce schema
        post_validation_t0 = time.perf_counter()
        try:
            questions_data = parsed_json.get("questions", [])
            perf_metrics.set_meta(raw_questions_returned=len(questions_data))
            raw_validated: List[GeneratedQuestion] = []
            skipped_invalid: List[str] = []
            valid_markers = extract_valid_source_markers(pdf_context_text)

            raw_validated.extend(self._validate_question_dicts(
                questions_data, target_topic, target_diff, pdf_context_text, valid_markers, skipped_invalid
            ))

            # ── Verification stage (dedup + source checks + optional batched model check) ──
            verify_stats: Dict[str, Any] = {}
            with perf_metrics.stage("verification"):
                raw_validated = self._verify_questions(
                    raw_validated, pdf_context_text, [], verify_stats, exclude_texts=exclude_questions
                )

                # Cloud path: one bounded top-up call to replace rejected/duplicate questions
                shortfall = target_count - len(raw_validated)
                if (shortfall > 0 and self.llm_service.provider in ("groq", "openai")
                        and (verify_stats.get("rejected") or verify_stats.get("duplicates_removed"))):
                    verify_stats["top_up_requested"] = shortfall
                    avoid = "\n".join([f"- {q.question}" for q in raw_validated]
                                      + [f"- {t}" for t in (exclude_questions or [])])
                    topup_json, topup_err = self.llm_service.generate_json(
                        system_prompt=self.build_system_prompt(few_shot_examples),
                        user_prompt=(
                            f"AUTHORITATIVE PDF CONTENT:\n{pdf_context_text}\n\n"
                            f"Generate exactly {shortfall} NEW {target_diff} questions on {target_topic} "
                            f"({', '.join(target_types)}), each testing a fact stated explicitly in the PDF content. "
                            f"Do not repeat or rephrase these existing questions:\n{avoid}\n\nReturn valid JSON only."
                        ),
                        temperature=0.25,
                        max_tokens=max(1500, shortfall * 400),
                    )
                    if not topup_err and isinstance(topup_json, dict):
                        extra = self._validate_question_dicts(
                            topup_json.get("questions", []), target_topic, target_diff,
                            pdf_context_text, valid_markers, skipped_invalid, start_index=len(raw_validated) + 1,
                        )
                        added = self._verify_questions(
                            extra, pdf_context_text, raw_validated, verify_stats, exclude_texts=exclude_questions
                        )
                        verify_stats["top_up_accepted"] = len(added)
                        raw_validated.extend(added)
            perf_metrics.set_meta(verification=verify_stats or None)

            if skipped_invalid:
                import logging
                logging.warning(
                    "Some questions were skipped during validation: %s",
                    "; ".join(skipped_invalid),
                )

            if not raw_validated:
                raise ValueError(
                    f"Generated quiz output failed validation: 0 valid questions produced. "
                    f"Errors: {'; '.join(skipped_invalid)}"
                )

            # Harmonize questions to enforce exact requested count and type proportions
            validated_questions = self._harmonize_questions(
                questions=raw_validated,
                target_count=target_count,
                type_counts=type_counts,
                target_topic=target_topic,
                target_diff=target_diff
            )
            perf_metrics.add_time("post_validation", time.perf_counter() - post_validation_t0)
            perf_metrics.set_meta(post_validation_rejected=max(0, len(questions_data) - len(raw_validated)))
            assembly_t0 = time.perf_counter()

            validation_notes = [
                f"Requested: {target_count} questions ({target_diff} difficulty)",
                f"Delivered: {len(validated_questions)} validated questions",
                f"Document grounding: Anchored in {len(pdf_context_text)} characters of extracted text."
            ]
            if partial_delivery_note:
                validation_notes.append(f"Batch Delivery Notice: {partial_delivery_note}")
            status_counts: Dict[str, int] = {}
            for vq in validated_questions:
                if vq.verification_status:
                    status_counts[vq.verification_status] = status_counts.get(vq.verification_status, 0) + 1
            if status_counts or verify_stats:
                parts = [f"{n} {s.replace('_', ' ')}" for s, n in sorted(status_counts.items())]
                rejected = verify_stats.get("rejected", [])
                if rejected:
                    parts.append(f"{len(rejected)} rejected/regenerated ({', '.join(sorted(set(rejected)))})")
                if verify_stats.get("duplicates_removed"):
                    parts.append(f"{verify_stats['duplicates_removed']} duplicates removed")
                validation_notes.append(
                    "Answer Verification: " + "; ".join(parts) + ". Automated checks compare answers with the "
                    "source text; they reduce but do not eliminate incorrect answer keys."
                )
            if topic_warning:
                validation_notes.append(f"Grounding Notice: {topic_warning}")
            if missing_topics:
                validation_notes.append(
                    f"Topic Coverage Notice: Some requested subtopics had minimal document presence: {', '.join(missing_topics)}."
                )
            if selected_sections:
                validation_notes.append(
                    f"Section Coverage: Sourced from sections: {', '.join(selected_sections[:4])}."
                )

            provider_name = self.llm_service.provider.upper()
            model_name = self.llm_service.model

            if self.llm_service.provider == "local":
                source_grounding = f"Fine-Tuned Open-Source Model ({model_name} + LoRA Adapter) grounded on uploaded PDF"
                gen_note = (
                    f"✨ Live Fine-Tuned Model Generation: Formulated locally by open-source model ({model_name} + LoRA) "
                    f"strictly grounded in uploaded PDF passages without external API calls."
                )
            else:
                source_grounding = "Authoritative uploaded PDF document"
                gen_note = f"✨ Live AI Generated: Formulated by {provider_name} ({model_name}) using {len(example_ids)} dataset exemplars for in-context style guidance."

            assembled_quiz = GeneratedQuiz(
                title=str(parsed_json.get("title", f"Quiz on {target_topic}")),
                topic=str(parsed_json.get("topic", target_topic)),
                difficulty=target_diff,
                questions=validated_questions,
                source_grounding=source_grounding,
                dataset_example_ids=example_ids,
                is_demo_mode=False,
                generation_note=gen_note,
                topic_warning=topic_warning,
                validation_notes=validation_notes,
                selected_sections=selected_sections,
                topic_coverage=topic_coverage,
                missing_topics=missing_topics,
            )
            perf_metrics.add_time("result_assembly", time.perf_counter() - assembly_t0)
            return assembled_quiz

        except Exception as ve:
            raise ValueError(f"Failed to validate LLM output structure: {str(ve)}")

    def _model_checker(self) -> Optional[LLMService]:
        """LLM used for the batched verification check, or None (see answer_verifier.model_verifier_mode)."""
        import answer_verifier
        provider = getattr(self.llm_service, "provider", None)
        if answer_verifier.model_verifier_mode(provider) != "cloud":
            return None
        if provider in ("groq", "openai"):
            return self.llm_service  # same provider that already received the PDF excerpt
        if provider == "local":
            # Explicit opt-in (QUIZ_VERIFIER=cloud): sends passages to the configured cloud provider
            for cloud in ("groq", "openai"):
                svc = LLMService(provider=cloud)
                if svc.has_active_credentials():
                    return svc
        return None

    def _verify_questions(
        self,
        questions: List[GeneratedQuestion],
        pdf_context_text: str,
        existing: List[GeneratedQuestion],
        stats: Dict[str, Any],
        exclude_texts: Optional[List[str]] = None,
    ) -> List[GeneratedQuestion]:
        """
        Verification stage: drop duplicates, run deterministic source checks on questions not
        already verified during local generation, then one batched model check (when enabled).
        Returns the accepted questions; records counts/reasons in `stats`.
        """
        import answer_verifier
        from local_model_service import are_questions_duplicate, parse_context_passages

        kept: List[GeneratedQuestion] = []
        for q in questions:
            prior = [o.question for o in existing + kept] + list(exclude_texts or [])
            if any(are_questions_duplicate(q.question, other) for other in prior):
                stats["duplicates_removed"] = stats.get("duplicates_removed", 0) + 1
                continue
            kept.append(q)
        if not answer_verifier.verification_enabled():
            return kept

        passages = parse_context_passages(pdf_context_text)

        def _passage_for(q: GeneratedQuestion) -> str:
            pid = q.source_passage_id or ""
            if pid.startswith("P") and pid[1:].isdigit() and 0 < int(pid[1:]) <= len(passages):
                return passages[int(pid[1:]) - 1]["text"]
            return pdf_context_text

        accepted: List[GeneratedQuestion] = []
        for q in kept:
            if q.verification_status is None:  # not verified during generation (cloud path)
                verdict = answer_verifier.verify_against_source(q.model_dump(), _passage_for(q))
                q.verification_status = verdict["status"]  # advisory: never rejects
                q.verification_notes = list(verdict["reasons"])
            accepted.append(q)

        checker = self._model_checker()
        if checker is not None and accepted:
            shared = pdf_context_text if any(not q.source_passage_id for q in accepted) else None
            verdicts = answer_verifier.llm_verify_batch(
                checker,
                [{"id": str(i), "source": _passage_for(q), "question": q.question,
                  "question_type": q.question_type, "options": q.options,
                  "correct_answer": q.correct_answer, "explanation": q.explanation}
                 for i, q in enumerate(accepted)],
                shared_source=shared,
            )
            checked: List[GeneratedQuestion] = []
            for q, v in zip(accepted, verdicts):
                if v is None:
                    stats["model_check_unavailable"] = stats.get("model_check_unavailable", 0) + 1
                elif not v["agrees"]:
                    stats.setdefault("rejected", []).extend(v["reasons"])
                    continue
                else:
                    q.verification_status = answer_verifier.combine_status(q.verification_status, True)
                checked.append(q)
            accepted = checked
        return accepted

    def _validate_question_dicts(
        self,
        questions_data: List[Dict[str, Any]],
        target_topic: str,
        target_diff: str,
        pdf_context_text: str,
        valid_markers: List[Dict[str, Any]],
        skipped_invalid: List[str],
        start_index: int = 1,
    ) -> List[GeneratedQuestion]:
        """Structural / alignment / provenance validation of raw question dicts (local or cloud)."""
        validated: List[GeneratedQuestion] = []
        for i, q in enumerate(questions_data, start_index):
            qid = q.get("question_id") or f"Q{i}"
            qtype = q.get("question_type", "MCQ")

            opts = q.get("options")
            if qtype == "MCQ":
                if isinstance(opts, list) and len(opts) >= 4:
                    opts = {"A": opts[0], "B": opts[1], "C": opts[2], "D": opts[3]}
                elif not isinstance(opts, dict) or len(opts) < 4:
                    # Cannot silently invent MCQ options — skip this question
                    skipped_invalid.append(
                        f"{qid}: MCQ options missing or incomplete — skipped"
                    )
                    continue
            else:
                opts = None

            ans = str(q.get("correct_answer", "")).strip()
            if qtype == "MCQ" and opts:
                # Clean common letter prefixes like "Option A", "A)", "A."
                cleaned_prefix = re.sub(r"^(?:option\s+)?([A-Da-d])[\)\.:\s].*$", r"\1", ans).strip()
                if cleaned_prefix.upper() in ["A", "B", "C", "D"]:
                    ans = cleaned_prefix.upper()
                else:
                    # If answer is text matching an option, convert to letter
                    for letter, text in opts.items():
                        if ans.lower() == text.lower() or ans.lower() == f"({letter.lower()})":
                            ans = letter
                            break
                if ans.upper() in ["A", "B", "C", "D"]:
                    ans = ans.upper()
                else:
                    skipped_invalid.append(
                        f"{qid}: MCQ correct_answer '{ans}' is not a valid option letter — skipped"
                    )
                    continue

            elif qtype == "True/False":
                ans = "True" if "true" in ans.lower() else "False"

            try:
                q_text = str(q.get("question", "")).strip()
                q_expl = str(q.get("explanation", "")).strip() or "See source document."
                validate_question_answer_alignment(
                    question=q_text,
                    correct_answer=ans,
                    qtype=qtype,
                    options=opts,
                    explanation=q_expl,
                    context=pdf_context_text
                )

                # Validate and sanitize model-reported provenance against context markers
                raw_p = q.get("source_page")
                raw_s = q.get("source_section")
                clean_p, clean_s = validate_and_clean_provenance(raw_p, raw_s, valid_markers)

                if raw_p is not None and clean_p is None:
                    skipped_invalid.append(
                        f"{qid}: Model-reported source reference (Page {raw_p}) was invalid or nonexistent — sanitized to null"
                    )
                elif raw_s is not None and clean_s is None:
                    skipped_invalid.append(
                        f"{qid}: Model-reported source section ({raw_s}) was invalid or nonexistent — sanitized to null"
                    )

                validated_q = GeneratedQuestion(
                    question_id=qid,
                    question=q_text,
                    question_type=qtype,
                    options=opts,
                    correct_answer=ans,
                    explanation=q_expl,
                    topic=str(q.get("topic", target_topic)),
                    difficulty=str(q.get("difficulty", target_diff)),
                    is_saved_dataset=False,
                    source_page=clean_p,
                    source_section=clean_s,
                    source_passage_id=q.get("source_passage_id"),
                    evidence=(str(q["evidence"]).strip() or None) if q.get("evidence") else None,
                    verification_status=q.get("verification_status"),
                    verification_notes=list(q.get("verification_notes") or []),
                )
                validated.append(validated_q)
            except Exception as pydantic_err:
                skipped_invalid.append(f"{qid}: validation failed — {pydantic_err}")
        return validated

    def _harmonize_questions(
        self,
        questions: List[GeneratedQuestion],
        target_count: int,
        type_counts: Dict[str, int],
        target_topic: str,
        target_diff: str
    ) -> List[GeneratedQuestion]:
        """
        Enforces exact question count and question type distribution.
        If the LLM under-generated or over-generated, balances types accordingly.
        """
        if not questions:
            return []

        # If specific type breakdown requested, group and select
        if type_counts:
            by_type: Dict[str, List[GeneratedQuestion]] = {}
            for q in questions:
                by_type.setdefault(q.question_type, []).append(q)

            selected = []
            for qtype, needed in type_counts.items():
                available = by_type.get(qtype, [])
                selected.extend(available[:needed])

            # Fill remaining slots up to target_count if needed
            selected_ids = {id(q) for q in selected}
            for q in questions:
                if id(q) not in selected_ids and len(selected) < target_count:
                    selected.append(q)
                    selected_ids.add(id(q))

            final_list = selected[:target_count]
        else:
            final_list = questions[:target_count]

        # Renumber question IDs sequentially (Q1, Q2, ...)
        for idx, q in enumerate(final_list, 1):
            q.question_id = f"Q{idx}"

        return final_list

    def _generate_demo_quiz(
        self,
        parsed_params: Dict[str, Any],
        example_ids: List[str],
        topic_warning: Optional[str] = None,
        progress_callback: Optional[Any] = None,
    ) -> GeneratedQuiz:
        """
        Demo Mode: retrieves verified questions matching the requested topic and types
        directly from genquiz_dataset.csv. Explicitly labeled as saved records.
        """
        count = parsed_params["count"]
        types = parsed_params["question_types"]
        type_counts = parsed_params.get("type_counts", {})
        topic = parsed_params["topic"]
        difficulty = parsed_params["difficulty"]

        if progress_callback:
            from local_model_service import _safe_progress_callback
            _safe_progress_callback(
                progress_callback,
                1,
                1,
                f"Retrieving {count} verified questions from seed dataset...",
                stage="demo",
                total_questions=count,
            )

        # Find topic-matched records
        topic_records = self.dataset_manager.get_topic_matching_records(topic)
        is_topic_fallback = False

        if topic_records.empty:
            # Topic has no records in our 50-item dataset
            is_topic_fallback = True
            available_records = self.dataset_manager.df.copy()
            demo_note = (
                f"ℹ️ DEMO MODE NOTICE: Our 50-item seed dataset has no saved questions matching '{topic}'. "
                "Retrieved general Generative AI records to demonstrate assessment format."
            )
        else:
            available_records = topic_records
            demo_note = (
                f"ℹ️ DEMO MODE ACTIVE: Retrieved {min(count, len(available_records))} verified saved questions "
                f"matching topic '{topic}' directly from genquiz_dataset.csv. (No live API call was made)."
            )

        # Select questions respecting type_counts if specified (e.g. 3 MCQs, 2 Short Answer)
        selected_rows = []
        if type_counts:
            for qtype, needed in type_counts.items():
                matching_type = available_records[available_records["question_type"] == qtype]
                if len(matching_type) >= needed:
                    selected_rows.append(matching_type.head(needed))
                elif not matching_type.empty:
                    selected_rows.append(matching_type)
                    # If short of questions, borrow from other question types within the same topic
                    shortage = needed - len(matching_type)
                    alt_records = available_records[~available_records.index.isin(matching_type.index)]
                    if not alt_records.empty:
                        selected_rows.append(alt_records.head(shortage))

        if selected_rows:
            sampled_df = pd.concat(selected_rows).drop_duplicates().head(count)
            # If still under count, top-up with remaining records from the same topic
            if len(sampled_df) < count:
                remaining = available_records[~available_records.index.isin(sampled_df.index)]
                if not remaining.empty:
                    sampled_df = pd.concat([sampled_df, remaining.head(count - len(sampled_df))])
        else:
            # Filter by types if specified
            if types:
                type_filtered = available_records[available_records["question_type"].isin(types)]
                if len(type_filtered) >= count:
                    available_records = type_filtered
                else:
                    # Top-up with other records matching the requested type from the dataset
                    type_topup = self.dataset_manager.df[
                        self.dataset_manager.df["question_type"].isin(types) &
                        ~self.dataset_manager.df.index.isin(type_filtered.index)
                    ]
                    available_records = pd.concat([type_filtered, type_topup])
            if len(available_records) < count:
                extra_all = self.dataset_manager.df[~self.dataset_manager.df.index.isin(available_records.index)]
                available_records = pd.concat([available_records, extra_all])
            sampled_df = available_records.head(count)

        demo_questions: List[GeneratedQuestion] = []
        for i, (_, row) in enumerate(sampled_df.iterrows(), 1):
            qtype = str(row["question_type"])
            opts = None
            ans = str(row["correct_answer"]).strip()

            if qtype == "MCQ":
                opts = {
                    "A": str(row.get("option_a", "")),
                    "B": str(row.get("option_b", "")),
                    "C": str(row.get("option_c", "")),
                    "D": str(row.get("option_d", "")),
                }
                for letter, text in opts.items():
                    if ans.lower() == text.lower():
                        ans = letter
                        break

            demo_questions.append(
                GeneratedQuestion(
                    question_id=f"SAVED-{row['question_id']}",
                    question=str(row["question"]),
                    question_type=qtype,
                    options=opts,
                    correct_answer=ans,
                    explanation=str(row["explanation"]),
                    topic=str(row["topic"]),
                    difficulty=str(row["difficulty"]),
                    is_saved_dataset=True
                )
            )

        validation_notes = [
            f"Requested: {count} questions ({difficulty} difficulty)",
            f"Delivered: {len(demo_questions)} verified questions from genquiz_dataset.csv",
            "Mode: Offline Demo Mode (Zero external API calls made)"
        ]
        if topic_warning:
            validation_notes.append(f"Document Coverage: {topic_warning}")

        return GeneratedQuiz(
            title=f"Demo Quiz — {topic if not is_topic_fallback else 'Generative AI'} (Saved Dataset Questions)",
            topic=topic,
            difficulty=difficulty,
            questions=demo_questions,
            source_grounding="Demo Mode: Loaded from verified genquiz_dataset.csv records",
            dataset_example_ids=[row["question_id"] for _, row in sampled_df.iterrows()],
            is_demo_mode=True,
            generation_note=demo_note,
            topic_warning=topic_warning,
            validation_notes=validation_notes
        )
