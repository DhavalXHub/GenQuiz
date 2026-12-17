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

import os
import re
import time
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
from pydantic import BaseModel, field_validator, model_validator
from dataset import DatasetManager
from llm_service import LLMService
from pdf_processor import prioritize_topic_passages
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


MAX_SUPPORTED_QUESTIONS = int(os.getenv("MAX_SUPPORTED_QUESTIONS", "100"))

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
    r"\b(?:upload\s+(?:mechanics|pdf|document)|adobe\s+acrobat|pdf\s+(?:reader|viewer|software|metadata|structure))\b",
    re.IGNORECASE,
)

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

    # Reject unsupported author attributions
    if UNSUPPORTED_AUTHOR_REGEX.search(q_clean):
        raise ValueError(
            f"Unsupported author attribution in question: '{q_clean}'. "
            "Questions must test technical concepts and facts from the text, not author opinions or recommendations."
        )

    # Reject irrelevant file format / software questions
    if IRRELEVANT_FILE_FORMAT_REGEX.search(q_clean):
        ctx_has_format = False
        if context:
            c_low = context.lower()
            ctx_has_format = any(t in c_low for t in [".pdf", ".docx", ".txt", "file extension", "adobe acrobat", "file format"])
        if not ctx_has_format:
            raise ValueError(
                f"Irrelevant file format or metadata question: '{q_clean}'. "
                "Questions about file extensions or PDF mechanics are not present in source context."
            )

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
        if re.search(r"_{2,}", q_clean):
            raise ValueError(f"True/False question stem must be a declarative statement, but contains fill-in-the-blank syntax: '{q_clean}'.")
        if re.search(r"\b(?:option\s+)?[A-D][\)\.:]\s+", q_clean, re.IGNORECASE):
            raise ValueError("True/False question stem contains multiple-choice option markers.")
        if q_clean.strip().endswith("?") and q_clean.lower().startswith(("what ", "which ", "how ", "why ", "where ", "when ", "who ")):
            raise ValueError(f"True/False question stem cannot be an open interrogative question: '{q_clean}'.")
        if a_clean.lower() not in {"true", "false"}:
            raise ValueError(f"True/False correct_answer must be 'True' or 'False'; got '{a_clean}'.")

    # 3. Short Answer Validation
    elif qtype == "Short Answer":
        if re.search(
            r"\b(?:summarize\s+(?:the\s+)?(?:main\s+point|first\s+page)|overview\s+of\s+(?:the\s+)?pdf|read\s+(?:the\s+)?document)\b",
            q_clean,
            re.IGNORECASE,
        ):
            raise ValueError(f"Short answer question is a generic meta-instruction: '{q_clean}'.")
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
    Extracts all valid (document, page, section) markers actually present in the context text.
    Matches:
      === [Source: Document: Z | Page X | Section: Y] ===
      === [Source: Document: Z | Section: Y] ===
      === [Source: Page X | Section: Y] ===
      === [Source: Section: Y] ===
    """
    if not context_text:
        return []
    pattern = re.compile(
        r"===\s*\[Source:\s*(?:Document:\s*([^|\]]+)\s*\|\s*)?(?:Page\s+(\d+)\s*\|\s*Section:\s*([^\]]+)|Section:\s*([^\]]+))\]\s*===",
        re.IGNORECASE,
    )
    markers = []
    for match in pattern.finditer(context_text):
        doc_name = match.group(1).strip() if match.group(1) else None
        if match.group(2) is not None:
            try:
                page_num = int(match.group(2))
                section_name = match.group(3).strip()
                markers.append({"document": doc_name, "page": page_num, "section": section_name})
            except (ValueError, TypeError):
                continue
        elif match.group(4) is not None:
            section_name = match.group(4).strip()
            markers.append({"document": doc_name, "page": None, "section": section_name})
    return markers


def validate_and_clean_provenance(
    raw_page: Any,
    raw_section: Any,
    valid_markers: List[Dict[str, Any]],
    raw_doc: Any = None,
    return_doc: bool = False,
):
    """
    Validates model-reported source page, section, and optional document against the actual
    source markers provided in the context request.

    Rules:
    - Never invent page numbers or section names.
    - If valid_markers is empty: returns (None, None) or (None, None, None).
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
    - If reliable attribution cannot be established, returns (None, None) or (None, None, None).
    - Preserves source document metadata when markers contain 'Document: ...'.
    """
    if not valid_markers:
        return (None, None, None) if return_doc else (None, None)

    cleaned_sec = str(raw_section).strip() if raw_section is not None else ""
    cleaned_doc = str(raw_doc).strip() if raw_doc is not None else ""

    def _resolve_doc(matched_marker: Optional[Dict[str, Any]]) -> Optional[str]:
        if cleaned_doc:
            c_low = cleaned_doc.lower()
            if matched_marker and matched_marker.get("document"):
                m_doc = matched_marker["document"]
                if c_low in m_doc.lower() or m_doc.lower() in c_low:
                    return m_doc
            # Look for any marker matching cleaned_doc
            for m in valid_markers:
                if m.get("document") and (c_low in m["document"].lower() or m["document"].lower() in c_low):
                    return m["document"]
        elif matched_marker and matched_marker.get("document"):
            return matched_marker["document"]
        return None

    # Case 1: raw_page is provided
    if raw_page is not None:
        try:
            page_int = int(raw_page)
        except (ValueError, TypeError):
            return (None, None, None) if return_doc else (None, None)

        if page_int < 1:
            return (None, None, None) if return_doc else (None, None)

        page_markers = [m for m in valid_markers if m.get("page") == page_int]
        if not page_markers:
            # Nonexistent page number
            return (None, None, None) if return_doc else (None, None)

        if cleaned_sec:
            # Section was explicitly provided: MUST match an actual section marker on this page
            c_low = cleaned_sec.lower()
            matched = next(
                (m for m in page_markers if c_low in m["section"].lower() or m["section"].lower() in c_low),
                None,
            )
            if matched:
                doc_res = _resolve_doc(matched)
                return (page_int, matched["section"], doc_res) if return_doc else (page_int, matched["section"])
            # If the only marker on this page is a generic placeholder like "General Overview", accept the page with verified marker
            if len(page_markers) == 1 and page_markers[0]["section"].lower() in {"general", "general overview", "context", "document", "overview"}:
                doc_res = _resolve_doc(page_markers[0])
                return (page_int, page_markers[0]["section"], doc_res) if return_doc else (page_int, page_markers[0]["section"])
            # Explicit section did NOT match -> MUST reject (never substitute with another distinct section!)
            return (None, None, None) if return_doc else (None, None)

        # Section was omitted/None: retain verified page without inventing a section
        matched_doc = _resolve_doc(page_markers[0] if page_markers else None)
        return (page_int, None, matched_doc) if return_doc else (page_int, None)

    # Case 2: raw_page is None (e.g. unpaged document with section-only markers)
    if cleaned_sec:
        section_only_markers = [m for m in valid_markers if m.get("page") is None]
        c_low = cleaned_sec.lower()
        matched = next(
            (m for m in section_only_markers if c_low in m["section"].lower() or m["section"].lower() in c_low),
            None,
        )
        if matched:
            doc_res = _resolve_doc(matched)
            return (None, matched["section"], doc_res) if return_doc else (None, matched["section"])

    return (None, None, None) if return_doc else (None, None)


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
    source_document: Optional[str] = None
    # Internal grounding / verification metadata (see answer_verifier)
    source_passage_id: Optional[str] = None
    evidence: Optional[str] = None
    verification_status: Optional[str] = None
    verification_notes: List[str] = []
    slot_index: Optional[int] = None
    expected_type: Optional[str] = None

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

    @model_validator(mode="after")
    def normalize_question_fields(self) -> "GeneratedQuestion":
        """Enforce canonical schema rules and prevent question-type field cross-contamination."""
        if self.question_type in {"Short Answer", "True/False"}:
            self.options = None
        elif self.question_type == "MCQ":
            if not self.options or not isinstance(self.options, dict):
                # Ensure options is at least an empty dict or valid
                pass
        return self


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

    # Large assessment integrity and continuation fields
    requested_count: Optional[int] = None
    generated_count: Optional[int] = None
    validated_count: Optional[int] = None
    rejected_count: Optional[int] = None
    duplicate_count: Optional[int] = None
    final_question_count: Optional[int] = None
    delivery_status: Optional[str] = "complete"
    delivery_reason: Optional[str] = None
    can_continue: Optional[bool] = False
    remaining_count: Optional[int] = 0
    config_snapshot: Optional[Dict[str, Any]] = None
    detected_conflicts: List[Dict[str, Any]] = []
    type_allocation: Dict[str, int] = {}
    assessment_spec: Optional[Dict[str, Any]] = None
    slot_allocations: Optional[List[Dict[str, Any]]] = None
    missing_slots: Optional[List[Dict[str, Any]]] = None
    source_documents: Optional[List[str]] = None
    document_names: Optional[List[str]] = None


def build_slot_allocations(
    target_count: int,
    type_counts: Optional[Dict[str, int]] = None,
    allowed_types: Optional[List[str]] = None,
    topic: str = "General",
    difficulty: str = "Medium",
) -> List[Dict[str, Any]]:
    """
    Builds the explicit, ordered slot specification for an assessment.
    Ensures every question position has a deterministic expected type and constraints.
    """
    if not type_counts and allowed_types:
        from assessment_config import CanonicalAssessmentConfig
        type_counts = CanonicalAssessmentConfig.allocate_types(target_count, allowed_types)
    elif not type_counts:
        type_counts = {"MCQ": target_count}

    slots: List[Dict[str, Any]] = []
    slot_num = 1
    for qtype, needed in type_counts.items():
        for _ in range(needed):
            if slot_num <= target_count:
                slots.append({
                    "slot": slot_num,
                    "question_id": f"Q{slot_num}",
                    "expected_type": qtype,
                    "topic": topic,
                    "difficulty": difficulty,
                })
                slot_num += 1
    fallback_type = list(type_counts.keys())[0] if type_counts else "MCQ"
    while slot_num <= target_count:
        slots.append({
            "slot": slot_num,
            "question_id": f"Q{slot_num}",
            "expected_type": fallback_type,
            "topic": topic,
            "difficulty": difficulty,
        })
        slot_num += 1
    return slots


def format_question_source_label(
    source_page: Any,
    source_section: Any,
    source_document: Optional[str] = None,
) -> Optional[str]:
    """
    Format honest question-level provenance tag for display.
    - Multi-doc: 'MongoDB.pdf • Page 3 • Multi-Head Attention'
    - Single doc: 'Page 3 · Multi-Head Attention'
    - Section only: 'Section · Attention Mechanism'
    - No verified provenance: None (never displays Page None or fabricated labels)
    """
    doc_prefix = f"{source_document} · " if source_document else ""
    has_page = source_page is not None
    raw_sec = source_section
    has_sec = bool(
        raw_sec
        and str(raw_sec).strip()
        and str(raw_sec).strip().lower() not in {"general", "general overview", "context"}
    )

    if has_page and has_sec:
        return f"{doc_prefix}Page {source_page} · {str(raw_sec).strip()}"
    elif has_page:
        return f"{doc_prefix}Page {source_page}"
    elif has_sec:
        return f"{doc_prefix}Section · {str(raw_sec).strip()}"
    elif source_document:
        return str(source_document)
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
    count_match = re.search(r"\b(\d{1,3})\s*(?:more|additional|extra|new)?\s*(?:questions|items|queries|qs)\b", cleaned)
    if count_match:
        count = int(count_match.group(1))
    else:
        gen_match = re.search(r"(?:generate|create|make|give me|continue(?:\s+generating)?)\s+(\d{1,3})\b", cleaned)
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

    # Detect Short Answer (must not match bare 'short' in e.g. '5 short True/False questions')
    m_sa = re.search(r"(\d{1,3})\s*(?:short[\s-]*(?:answer|response|question)[s]?|brief[\s-]*(?:answer|response|question)[s]?|free[\s-]*response(?:[\s-]*questions?)?|descriptive(?:[\s-]*questions?)?|subjective(?:[\s-]*questions?)?|written(?:[\s-]*(?:answer|response|question)[s]?)?|open[\s-]*ended(?:[\s-]*questions?)?|s[\s/]*a)", cleaned)
    if m_sa:
        type_counts["Short Answer"] = int(m_sa.group(1))
        if "Short Answer" not in question_types:
            question_types.append("Short Answer")
    elif re.search(r"\b(?:short[\s-]*answer[s]?|short[\s-]*response[s]?|free[\s-]*response[s]?|one[\s-]*word)\b", cleaned):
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

        if few_shot_examples:
            example_constraint = (
                "2. DATASET IN-CONTEXT EXAMPLES: The examples below illustrate the required formatting, clarity, and depth ONLY. "
                "Do NOT copy example questions, answers, or explanations. Formulate brand new questions and correct answers based solely on the uploaded PDF.\n"
            )
            examples_block = f"\n\nREFERENCE EXAMPLES FROM GENQUIZ VERIFIED DATASET:\n{examples_str}\n"
        else:
            example_constraint = (
                "2. DATASET IN-CONTEXT EXAMPLES: None supplied; follow the grounding rules and JSON schema strictly based solely on the uploaded PDF.\n"
            )
            examples_block = ""

        system_prompt = (
            "You are GenQuiz, an expert academic Generative AI quiz generation and assessment system.\n"
            "Your task is to create high-quality, pedagogically sound assessment questions.\n\n"
            "CRITICAL CONSTRAINTS:\n"
            "1. GROUNDING: All questions, answers, and explanations MUST be strictly grounded in the provided PDF excerpt. Do not fabricate facts.\n"
            f"{example_constraint}"
            "3. QUESTION-ANSWER COHERENCE: The correct_answer MUST specifically address the question asked. Never combine a question from the PDF with an answer from a different domain or example.\n"
            "4. PROVENANCE ATTRIBUTION: The context contains passage markers like '=== [Source: Document: Z | Page X | Section: Y] ===' or '=== [Source: Page X | Section: Y] ===' or '=== [Source: Section: Y] ==='. "
            "For each question, specify the exact 'source_document' (filename from the marker if present, or null), 'source_page' (integer or null if unpaged) and 'source_section' (string) matching the marker where the supporting evidence is located. "
            "If no page number is present in the marker, set source_page to null. If no marker is present or the attribution is uncertain, set both fields to null. Never invent or hallucinate page numbers.\n"
            "5. EVIDENCE: Each question must test one fact stated explicitly in the PDF excerpt. Copy the supporting sentence "
            "word for word into 'evidence'. Exactly one option may be correct; the other options must be clearly wrong according to the excerpt.\n"
            "6. NO AUTHOR ATTRIBUTIONS: Never invent recommendations, opinions, preferences, decisions, or attributions to authors, lecturers, or instructors (e.g. 'Why did Dr. X recommend/choose/prefer...'). Questions must test objective technical concepts, facts, mechanisms, and definitions from the text, not author opinions.\n"
            "7. NO FILE FORMAT / METADATA TRIVIA: Exclude questions about file extensions (.pdf, .docx, .txt), PDF viewing software, document upload mechanics, slide numbers, or document metadata unless the document itself is explicitly a course on those file formats.\n"
            "8. STRUCTURED JSON OUTPUT: You MUST return a single valid JSON object strictly matching this schema:\n"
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
            '      "source_document": "Document filename from marker or null",\n'
            '      "source_page": 1,\n'
            '      "source_section": "Exact section name from marker or null",\n'
            '      "evidence": "Exact sentence copied from the PDF excerpt that supports the correct answer"\n'
            '    }\n'
            '  ]\n'
            "}"
            f"{examples_block}"
        )
        return system_prompt

    def generate_quiz(
        self,
        pdf_text_or_dict: Any,
        user_prompt: Optional[str] = None,
        force_demo: bool = False,
        progress_callback: Optional[Any] = None,
        exclude_questions: Optional[List[str]] = None,
        config: Optional[Any] = None,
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
                config=config,
            )
            perf_metrics.set_meta(delivered_count=len(quiz.questions))
            return quiz

    def _generate_quiz_impl(
        self,
        pdf_text_or_dict: Any,
        user_prompt: Optional[str] = None,
        force_demo: bool = False,
        progress_callback: Optional[Any] = None,
        exclude_questions: Optional[List[str]] = None,
        config: Optional[Any] = None,
    ) -> GeneratedQuiz:
        """
        Main generation pipeline:
        1. Parse user prompt
        2. Prioritize relevant passages from PDF
        3. Retrieve matched few-shot exemplars from CSV dataset
        4. In live mode, call LLM; in demo mode, retrieve topic-matched dataset items
        5. Validate structured schema with Pydantic
        """
        if config is not None:
            target_topic = getattr(config, "interpreted_topic", None) or "General PDF Content"
            target_types = list(config.selected_question_types)
            type_counts = dict(config.type_allocation)
            target_diff = config.difficulty
            target_count = config.requested_count
            effective_user_prompt = config.user_prompt or ""
            pedagogical_emphasis = getattr(config, "interpreted_style", "conceptual")
            detected_conflicts = list(getattr(config, "detected_conflicts", []))
            config_snapshot = config.to_snapshot() if hasattr(config, "to_snapshot") else {}
            parsed_params = {
                "topic": target_topic,
                "question_types": target_types,
                "type_counts": type_counts,
                "difficulty": target_diff,
                "count": target_count,
                "emphasis": pedagogical_emphasis,
            }
        else:
            from prompt_interpreter import interpret_user_prompt
            from assessment_config import CanonicalAssessmentConfig
            parsed_params = parse_user_prompt(user_prompt or "")
            target_topic = parsed_params["topic"]
            target_types = parsed_params["question_types"]
            type_counts = parsed_params.get("type_counts", {})
            target_diff = parsed_params["difficulty"]
            target_count = parsed_params["count"]
            effective_user_prompt = user_prompt or ""
            pedagogical_emphasis = parsed_params.get("emphasis", "conceptual")

            # Enforce question count limit (1 <= target_count <= MAX_SUPPORTED_QUESTIONS)
            if target_count < 1:
                raise ValueError("INVALID_REQUEST: target_count must be at least 1.")
            if target_count > MAX_SUPPORTED_QUESTIONS:
                raise ValueError(
                    f"REQUEST_TOO_LARGE: Requested {target_count} questions exceeds "
                    f"maximum supported limit of {MAX_SUPPORTED_QUESTIONS}."
                )

            interp = interpret_user_prompt(user_prompt or "", current_count=target_count, current_difficulty=target_diff, current_types=target_types)
            detected_conflicts = interp.get("conflicts", [])
            canonical_obj = CanonicalAssessmentConfig(
                document_id="legacy",
                requested_count=target_count,
                selected_question_types=target_types,
                difficulty=target_diff,
                user_prompt=effective_user_prompt,
                interpreted_topic=target_topic,
                interpreted_style=pedagogical_emphasis,
                detected_conflicts=detected_conflicts,
            )
            config_snapshot = canonical_obj.to_snapshot()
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
            return self._generate_demo_quiz(
                parsed_params,
                example_ids,
                None,
                progress_callback=progress_callback,
                exclude_questions=exclude_questions,
            )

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
                user_prompt=user_prompt,
                enable_shortfall_recovery=True,
            )
            if not parsed_json:
                raise RuntimeError(f"Fine-Tuned Local Model quiz generation failed: {error_msg}")
            if error_msg:
                partial_delivery_note = error_msg
        else:
            # Build prompt instructions for Cloud LLM
            system_prompt = self.build_system_prompt(few_shot_examples)

            if target_count <= 10:
                type_breakdown_str = ""
                if type_counts:
                    breakdown_parts = [f"{cnt} {qtype}" for qtype, cnt in type_counts.items()]
                    type_breakdown_str = f"Specific type breakdown required: {', '.join(breakdown_parts)}."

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

                calculated_tokens = min(2800, max(1200, target_count * 180))
                parsed_json, error_msg = self.llm_service.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=user_message,
                    temperature=0.25,
                    max_tokens=calculated_tokens
                )
                if isinstance(parsed_json, list):
                    parsed_json = {"questions": parsed_json}
                elif isinstance(parsed_json, dict) and "questions" not in parsed_json:
                    for key in ["quiz", "items", "assessment", "mcqs", "data"]:
                        if isinstance(parsed_json.get(key), list):
                            parsed_json["questions"] = parsed_json[key]
                            break
                    if "questions" not in parsed_json:
                        for v in parsed_json.values():
                            if isinstance(v, list) and v and isinstance(v[0], dict) and "question" in v[0]:
                                parsed_json["questions"] = v
                                break
            else:
                # Section-Aware Batched Cloud Generation for question counts >10
                from section_planner import build_section_clusters, plan_section_batches
                from local_model_service import _safe_progress_callback
                from pdf_processor import segment_document_into_passages

                # Segment document into coherent passages across all pages
                doc_passages = segment_document_into_passages(
                    doc_to_process.get("page_texts"),
                    has_page_numbers=doc_to_process.get("has_page_numbers"),
                )
                clusters = build_section_clusters(doc_passages, target_topic=target_topic)
                if not clusters:
                    clusters = [{
                        "cluster_index": 1,
                        "passages": doc_passages,
                        "char_count": len(pdf_context_text),
                        "pages": [],
                        "sections": [target_topic],
                        "capacity": max(1, len(pdf_context_text) // 350),
                        "context_text": pdf_context_text,
                    }]

                batches, summary_meta = plan_section_batches(
                    clusters=clusters,
                    target_count=target_count,
                    type_counts=type_counts,
                    target_types=target_types,
                    max_batch_size=15,
                )

                accumulated_questions: List[Dict[str, Any]] = []
                batch_errors: List[str] = []
                all_cluster_contexts: List[str] = [b["context_text"] for b in batches]
                all_cluster_sections: List[str] = []
                for b in batches:
                    all_cluster_sections.extend(b.get("sections", []))
                if all_cluster_sections:
                    selected_sections = list(dict.fromkeys(all_cluster_sections))

                for b_idx, b_info in enumerate(batches, 1):
                    b_count = b_info["count"]
                    b_type_counts = b_info["type_counts"]
                    b_types = b_info["target_types"]
                    b_context = b_info.get("context_text") or pdf_context_text

                    if progress_callback:
                        _safe_progress_callback(
                            progress_callback,
                            len(accumulated_questions),
                            target_count,
                            f"Generating batch {b_idx}/{len(batches)} ({b_count} questions) across sections: {', '.join(b_info.get('sections', [])[:2])}...",
                            stage="generating",
                            provider=self.llm_service.provider,
                            total_questions=target_count,
                        )

                    b_breakdown_str = ""
                    if b_type_counts:
                        b_breakdown_parts = [f"{cnt} {qtype}" for qtype, cnt in b_type_counts.items()]
                        b_breakdown_str = f"Specific type breakdown required: {', '.join(b_breakdown_parts)}."

                    b_user_message = (
                        f"USER INSTRUCTIONS:\n{user_prompt}\n\n"
                        f"PARSED REQUIREMENTS:\n"
                        f"- Total Questions: {b_count}\n"
                        f"- Topic Focus: {target_topic}\n"
                        f"- Difficulty Level: {target_diff}\n"
                        f"- Question Types: {', '.join(b_types)}\n"
                        f"{b_breakdown_str}\n"
                        f"- Pedagogical Emphasis: {parsed_params['emphasis']}\n\n"
                        f"AUTHORITATIVE PDF CONTENT:\n{b_context}\n\n"
                        f"Generate exactly {b_count} questions based strictly on the above PDF excerpt. Return valid JSON only."
                    )

                    all_excludes = list(exclude_questions or [])
                    for q_item in accumulated_questions:
                        if isinstance(q_item, dict) and q_item.get("question"):
                            all_excludes.append(q_item["question"])

                    if all_excludes:
                        b_user_message += "\n\nDo not repeat or rephrase these previously asked questions:\n" + "\n".join(
                            f"- {t}" for t in all_excludes[-40:]
                        )

                    b_tokens = min(2800, max(1200, b_count * 180))
                    b_json, b_err = self.llm_service.generate_json(
                        system_prompt=system_prompt,
                        user_prompt=b_user_message,
                        temperature=0.25,
                        max_tokens=b_tokens
                    )

                    if b_json and isinstance(b_json.get("questions"), list):
                        accumulated_questions.extend(b_json["questions"])
                    elif b_err:
                        batch_errors.append(f"Batch {b_idx}: {b_err}")

                    # Dynamic cooling pause between batches to respect Groq TPM rate limits
                    if b_idx < len(batches):
                        time.sleep(2.0)

                parsed_json = {"questions": accumulated_questions}
                error_msg = "; ".join(batch_errors) if batch_errors and not accumulated_questions else None
                if batch_errors and accumulated_questions:
                    partial_delivery_note = f"Generated {len(accumulated_questions)} of {target_count} questions due to provider rate limit/errors: {'; '.join(batch_errors)}"

            if progress_callback:
                from local_model_service import _safe_progress_callback
                _safe_progress_callback(
                    progress_callback,
                    target_count,
                    target_count,
                    "Validating structured response against schema and source context...",
                    stage="validating",
                    provider=self.llm_service.provider,
                    total_questions=target_count,
                )

            if error_msg or not parsed_json or not parsed_json.get("questions"):
                raise RuntimeError(f"Live LLM quiz generation failed: {error_msg or 'No questions generated'}")

        # Validate with Pydantic and enforce schema
        post_validation_t0 = time.perf_counter()
        try:
            questions_data = parsed_json.get("questions", [])
            perf_metrics.set_meta(raw_questions_returned=len(questions_data))
            raw_validated: List[GeneratedQuestion] = []
            skipped_invalid: List[str] = []

            # If section planner created all_cluster_contexts, combine them so markers & verification check all passages
            all_contexts_combined = "\n\n".join(all_cluster_contexts) if ('all_cluster_contexts' in locals() and all_cluster_contexts) else pdf_context_text
            valid_markers = extract_valid_source_markers(all_contexts_combined)

            raw_validated.extend(self._validate_question_dicts(
                questions_data, target_topic, target_diff, all_contexts_combined, valid_markers, skipped_invalid,
                allowed_types=target_types,
            ))

            # ── Verification stage (dedup + source checks + optional batched model check) ──
            verify_stats: Dict[str, Any] = {}
            with perf_metrics.stage("verification"):
                raw_validated = self._verify_questions(
                    raw_validated, all_contexts_combined, [], verify_stats, exclude_texts=exclude_questions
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
                            f"AUTHORITATIVE PDF CONTENT:\n{all_contexts_combined[:12000]}\n\n"
                            f"Generate exactly {shortfall} NEW {target_diff} questions on {target_topic} "
                            f"({', '.join(target_types)}), each testing a fact stated explicitly in the PDF content. "
                            f"Do not repeat or rephrase these existing questions:\n{avoid}\n\nReturn valid JSON only."
                        ),
                        temperature=0.25,
                        max_tokens=min(950, max(500, shortfall * 150)),
                    )
                    if not topup_err and isinstance(topup_json, dict):
                        extra = self._validate_question_dicts(
                            topup_json.get("questions", []), target_topic, target_diff,
                            all_contexts_combined, valid_markers, skipped_invalid, start_index=len(raw_validated) + 1,
                            allowed_types=target_types,
                        )
                        added = self._verify_questions(
                            extra, all_contexts_combined, raw_validated, verify_stats, exclude_texts=exclude_questions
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
                target_diff=target_diff,
                allowed_types=target_types,
            )
            perf_metrics.add_time("post_validation", time.perf_counter() - post_validation_t0)
            perf_metrics.set_meta(post_validation_rejected=max(0, len(questions_data) - len(raw_validated)))
            assembly_t0 = time.perf_counter()

            validation_notes = [
                f"Requested: {target_count} questions ({target_diff} difficulty)",
                f"Delivered: {len(validated_questions)} validated questions",
                f"Document grounding: Anchored in {len(all_contexts_combined)} characters of extracted text."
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

            # Calculate slot allocations and missing slots
            slot_allocs = build_slot_allocations(
                target_count=target_count,
                type_counts=type_counts,
                allowed_types=target_types,
                topic=target_topic,
                difficulty=target_diff,
            )

            # Match validated questions to expected slots
            for idx, vq in enumerate(validated_questions, 1):
                vq.slot_index = idx
                if idx <= len(slot_allocs):
                    vq.expected_type = slot_allocs[idx - 1]["expected_type"]
                else:
                    vq.expected_type = vq.question_type

            missing_slots: List[Dict[str, Any]] = []
            final_count = len(validated_questions)
            is_partial = final_count < target_count
            remaining = max(0, target_count - final_count)

            if is_partial:
                delivered_by_type: Dict[str, int] = {}
                for vq in validated_questions:
                    delivered_by_type[vq.question_type] = delivered_by_type.get(vq.question_type, 0) + 1
                for s_info in slot_allocs:
                    s_type = s_info["expected_type"]
                    if delivered_by_type.get(s_type, 0) > 0:
                        delivered_by_type[s_type] -= 1
                    else:
                        missing_slots.append(s_info)

            deliv_status = "partial" if is_partial else "complete"

            deliv_reason = None
            if is_partial:
                if missing_slots:
                    m_breakdown = ", ".join(f"{m['expected_type']} (Slot {m['slot']})" for m in missing_slots[:3])
                    deliv_reason = f"Delivered {final_count} of {target_count} questions. Missing {len(missing_slots)} question(s): {m_breakdown}."
                elif partial_delivery_note:
                    deliv_reason = partial_delivery_note
                elif verify_stats.get("duplicates_removed") or verify_stats.get("rejected"):
                    removed = verify_stats.get("duplicates_removed", 0) + len(verify_stats.get("rejected", []))
                    deliv_reason = f"Delivered {final_count} verified questions. {removed} candidate questions were filtered out to avoid duplication or ungrounded claims."
                else:
                    deliv_reason = f"Delivered {final_count} grounded questions based on available document section capacity."

            assessment_spec = {
                "original_prompt": effective_user_prompt,
                "requested_count": target_count,
                "type_allocation": type_counts,
                "selected_question_types": target_types,
                "difficulty": target_diff,
                "topic": target_topic,
                "selected_sections": selected_sections,
                "provider": provider_name,
                "model": model_name,
                "document_id": getattr(config, "document_id", None) if config else None,
                "pedagogical_emphasis": pedagogical_emphasis,
                "slot_allocations": slot_allocs,
            }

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
                requested_count=target_count,
                generated_count=len(questions_data),
                validated_count=len(raw_validated),
                rejected_count=len(verify_stats.get("rejected", [])) + len(skipped_invalid),
                duplicate_count=verify_stats.get("duplicates_removed", 0),
                final_question_count=final_count,
                delivery_status=deliv_status,
                delivery_reason=deliv_reason,
                can_continue=is_partial,
                remaining_count=remaining,
                config_snapshot=config_snapshot,
                detected_conflicts=detected_conflicts,
                type_allocation=type_counts,
                assessment_spec=assessment_spec,
                slot_allocations=slot_allocs,
                missing_slots=missing_slots,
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
        allowed_types: Optional[List[str]] = None,
    ) -> List[GeneratedQuestion]:
        """Structural / alignment / provenance validation of raw question dicts (local or cloud)."""
        validated: List[GeneratedQuestion] = []
        for i, q in enumerate(questions_data, start_index):
            qid = q.get("question_id") or q.get("id") or f"Q{i}"
            raw_type = q.get("question_type") or q.get("questionType") or q.get("type") or "MCQ"
            raw_lower = str(raw_type).lower().replace("_", " ").replace("-", " ")
            if "true" in raw_lower or "tf" in raw_lower:
                qtype = "True/False"
            elif "short" in raw_lower or "sa" in raw_lower:
                qtype = "Short Answer"
            else:
                qtype = "MCQ"
            q["question_type"] = qtype

            if allowed_types and qtype not in allowed_types:
                skipped_invalid.append(
                    f"{qid}: Question type '{qtype}' is not allowed by configuration (permitted: {', '.join(allowed_types)}) — rejected"
                )
                continue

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

            ans = str(
                q.get("correct_answer")
                or q.get("correctAnswer")
                or q.get("answer")
                or q.get("correct_option")
                or q.get("correctOption")
                or q.get("answer_key")
                or ""
            ).strip()
            if qtype == "MCQ" and opts:
                # Clean common letter prefixes like "Option A", "A)", "A."
                cleaned_prefix = re.sub(r"^(?:option\s+)?([A-Da-d])[\)\.:\s].*$", r"\1", ans).strip()
                if cleaned_prefix.upper() in ["A", "B", "C", "D"]:
                    ans = cleaned_prefix.upper()
                else:
                    # If answer is text matching an option, convert to letter
                    for letter, text in opts.items():
                        if ans.lower() == text.lower() or ans.lower() == f"({letter.lower()})" or (len(ans) > 3 and ans.lower() in text.lower()):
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
                raw_doc = q.get("source_document")
                clean_p, clean_s, clean_doc = validate_and_clean_provenance(
                    raw_p, raw_s, valid_markers, raw_doc=raw_doc, return_doc=True
                )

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
                    source_document=clean_doc,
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
        target_diff: str,
        allowed_types: Optional[List[str]] = None,
    ) -> List[GeneratedQuestion]:
        """
        Enforces exact question count and question type distribution.
        If the LLM under-generated or over-generated, balances types accordingly.
        """
        if not questions:
            return []

        # Strictly retain ONLY questions matching allowed types
        eligible = [q for q in questions if not allowed_types or q.question_type in allowed_types]

        if type_counts:
            by_type: Dict[str, List[GeneratedQuestion]] = {}
            for q in eligible:
                by_type.setdefault(q.question_type, []).append(q)

            selected = []
            for qtype, needed in type_counts.items():
                available = by_type.get(qtype, [])
                selected.extend(available[:needed])

            final_list = selected[:target_count]
        else:
            final_list = eligible[:target_count]

        # Renumber question IDs sequentially (Q1, Q2, ...) and stamp slot identities
        for idx, q in enumerate(final_list, 1):
            q.question_id = f"Q{idx}"
            q.slot_index = idx
            q.expected_type = q.question_type

        return final_list

    def _generate_demo_quiz(
        self,
        parsed_params: Dict[str, Any],
        example_ids: List[str],
        topic_warning: Optional[str] = None,
        progress_callback: Optional[Any] = None,
        exclude_questions: Optional[List[str]] = None,
    ) -> GeneratedQuiz:
        """
        Demo Mode: retrieves verified questions matching the requested topic, difficulty, and
        types directly from genquiz_dataset.csv. Explicitly labeled as saved sample records,
        never fabricates extra questions, and makes zero external LLM/API calls.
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

        if self.dataset_manager.df is None or self.dataset_manager.df.empty:
            raise ValueError(
                "DEMO_DATASET_UNAVAILABLE: Demo mode requires 'genquiz_dataset.csv', "
                "which is not packaged in this deployment. Use a live AI provider (e.g. groq)."
            )

        base_df = self.dataset_manager.df.copy()
        excluded_norm = {str(q).strip().lower() for q in (exclude_questions or []) if str(q).strip()}
        if excluded_norm:
            base_df = base_df[~base_df["question"].astype(str).str.strip().str.lower().isin(excluded_norm)]

        allowed_types = list(types) if types else ["MCQ"]
        if type_counts and len(type_counts) > 1:
            allowed_types = list(dict.fromkeys(list(allowed_types) + list(type_counts.keys())))

        generic_topics = {"", "all", "general", "general pdf content", "extracted pdf subject"}
        is_specific_topic = str(topic or "").strip().lower() not in generic_topics

        def _prioritize_difficulty(df_in: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
            if df_in.empty or not difficulty:
                return df_in, len(df_in)
            diff_target = str(difficulty).strip().lower()
            exact_diff = df_in[df_in["difficulty"].astype(str).str.strip().str.lower() == diff_target]
            other_diff = df_in[df_in["difficulty"].astype(str).str.strip().str.lower() != diff_target]
            return pd.concat([exact_diff, other_diff]), len(exact_diff)

        topic_matched_df = pd.DataFrame()
        if is_specific_topic:
            matched = self.dataset_manager.get_topic_matching_records(topic)
            if not matched.empty:
                topic_matched_df = base_df[base_df.index.isin(matched.index)]

        is_topic_fallback = False
        if is_specific_topic and topic_matched_df.empty:
            is_topic_fallback = True
            candidate_df = base_df
        elif is_specific_topic:
            candidate_df = topic_matched_df
        else:
            candidate_df = base_df

        selected_rows = []
        multi_type_requested = bool(type_counts and len([k for k, v in type_counts.items() if v > 0]) > 1)
        exact_diff_matched_count = 0

        if multi_type_requested:
            ranked_candidates, exact_diff_matched_count = _prioritize_difficulty(candidate_df)
            for qtype, needed in type_counts.items():
                if needed <= 0:
                    continue
                already_picked = pd.concat(selected_rows).index if selected_rows else pd.Index([])
                pool = ranked_candidates[~ranked_candidates.index.isin(already_picked)]
                matching_type = pool[pool["question_type"] == qtype]
                if len(matching_type) >= needed:
                    selected_rows.append(matching_type.head(needed))
                elif not matching_type.empty:
                    selected_rows.append(matching_type)
                    shortage = needed - len(matching_type)
                    alt_records = pool[~pool.index.isin(matching_type.index)]
                    if not alt_records.empty:
                        selected_rows.append(alt_records.head(shortage))
            if selected_rows:
                sampled_df = pd.concat(selected_rows).drop_duplicates().head(count)
                if len(sampled_df) < count:
                    remaining = ranked_candidates[~ranked_candidates.index.isin(sampled_df.index)]
                    if not remaining.empty:
                        sampled_df = pd.concat([sampled_df, remaining.head(count - len(sampled_df))])
            else:
                sampled_df = base_df.iloc[0:0]
        else:
            # Strict type discipline (e.g. MCQ-only): never mix Short Answer / True-False into MCQs.
            type_scoped = candidate_df[candidate_df["question_type"].isin(allowed_types)]
            ranked_scoped, exact_diff_matched_count = _prioritize_difficulty(type_scoped)
            # When the user gave a specific topic that matched dataset records but has fewer than `count`
            # items (e.g. 4 Transformer MCQs when 5 asked), also allow exact-difficulty check honestly:
            # deliver what genuinely matches that topic instead of padding with unrelated subjects.
            sampled_df = ranked_scoped.head(count)

        delivered = len(sampled_df)
        exact_diff_delivered = 0
        if not sampled_df.empty and difficulty:
            diff_target = str(difficulty).strip().lower()
            exact_diff_delivered = int(
                (sampled_df["difficulty"].astype(str).str.strip().str.lower() == diff_target).sum()
            )

        diff_relaxed_count = max(0, delivered - exact_diff_delivered) if difficulty else 0
        shortfall = max(0, count - delivered)

        if is_topic_fallback:
            demo_note = (
                f"ℹ️ DEMO MODE NOTICE: Our 50-item seed dataset has no saved questions matching '{topic}'. "
                f"Retrieved {delivered} general Generative AI sample record(s) instead (zero API calls made)."
            )
        elif shortfall > 0:
            scope = f"topic '{topic}' " if is_specific_topic else ""
            demo_note = (
                f"ℹ️ DEMO MODE PARTIAL DELIVERY: Found only {delivered} matching {', '.join(allowed_types)} "
                f"sample record(s) for {scope}in genquiz_dataset.csv ({count} requested). "
                "No unrelated or fabricated questions were added."
            )
        else:
            scope = f"matching topic '{topic}' " if is_specific_topic else "from the seed dataset "
            demo_note = (
                f"ℹ️ DEMO MODE ACTIVE: Retrieved {delivered} verified sample question(s) {scope}"
                "directly from genquiz_dataset.csv (no live AI/API call was made)."
            )

        demo_questions: List[GeneratedQuestion] = []
        for _, row in sampled_df.iterrows():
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

        # Build slot allocations and stamp slot identities for demo quiz
        demo_slot_allocs = build_slot_allocations(
            target_count=count,
            type_counts=type_counts,
            allowed_types=allowed_types,
            topic=topic,
            difficulty=difficulty,
        )
        for idx, dq in enumerate(demo_questions):
            dq.slot_index = idx + 1
            if idx < len(demo_slot_allocs):
                dq.expected_type = demo_slot_allocs[idx]["expected_type"]
            else:
                dq.expected_type = dq.question_type

        demo_missing = demo_slot_allocs[len(demo_questions):] if len(demo_questions) < count else []
        demo_spec = {
            "original_prompt": parsed_params.get("raw_prompt", ""),
            "requested_count": count,
            "type_allocation": type_counts or {t: 0 for t in allowed_types},
            "selected_question_types": allowed_types,
            "difficulty": difficulty,
            "topic": topic,
            "provider": "DEMO",
            "model": "offline_dataset",
            "slot_allocations": demo_slot_allocs,
        }

        validation_notes = [
            f"Requested: {count} questions ({difficulty} difficulty)",
            f"Delivered: {len(demo_questions)} sample questions from genquiz_dataset.csv",
            "Mode: Offline Demo Dataset (Zero external API calls made)"
        ]
        if diff_relaxed_count > 0:
            validation_notes.append(
                f"Difficulty filter: {exact_diff_delivered} matched {difficulty}; "
                f"included {diff_relaxed_count} from adjacent difficulties in the seed dataset."
            )
        if shortfall > 0:
            validation_notes.append(
                f"Insufficient matching dataset records: only {len(demo_questions)} available of {count} requested."
            )
        if is_topic_fallback:
            validation_notes.append(f"Topic '{topic}' had no direct matches in the 50-item seed dataset; used general samples.")
        if topic_warning:
            validation_notes.append(f"Document Coverage: {topic_warning}")

        return GeneratedQuiz(
            title=f"Demo Quiz — {topic if not is_topic_fallback else 'Generative AI'} (Sample Dataset Questions)",
            topic=topic,
            difficulty=difficulty,
            questions=demo_questions,
            source_grounding="Demo Mode: Loaded from verified genquiz_dataset.csv sample records (no LLM call)",
            dataset_example_ids=[row["question_id"] for _, row in sampled_df.iterrows()],
            is_demo_mode=True,
            generation_note=demo_note,
            topic_warning=topic_warning,
            validation_notes=validation_notes,
            requested_count=count,
            generated_count=len(demo_questions),
            validated_count=len(demo_questions),
            rejected_count=0,
            duplicate_count=0,
            final_question_count=len(demo_questions),
            delivery_status="complete" if len(demo_questions) >= count else "partial",
            delivery_reason=(demo_note if len(demo_questions) < count else None),
            can_continue=False,
            remaining_count=max(0, count - len(demo_questions)),
            assessment_spec=demo_spec,
            slot_allocations=demo_slot_allocs,
            missing_slots=demo_missing,
            type_allocation=type_counts or {},
        )
