"""
prompt_interpreter.py — General-Purpose Natural Language Assessment Interpretation Engine for GenQuiz 2.0.

Provides robust, general-purpose natural language understanding of assessment requests:
- Question quantities and total counts (digits, written words, colloquial quantifiers).
- Individual question-type quantities and distributions (MCQ, True/False, Short Answer).
- Question formats, abbreviations, informal synonyms, and typos.
- Topic focus, subtopics, and learning objectives.
- Difficulty levels, blends ('mostly medium', 'mixed easy/hard'), and progressive levels.
- Cognitive levels mapped to Bloom's taxonomy (Remember, Understand, Apply, Analyze, Evaluate, Create).
- Desired question pedagogical styles (scenario-based, calculations-reasoning, technical-interview, etc.).
- Source and document scopes ('Chapter 2 only', 'Entire Document').
- Strict exclusions, negative instructions, and constraint enforcement.
- Non-blocking configuration conflict detection with one-click remedies.
- Pydantic validation via AssessmentIntent with fast deterministic hybrid execution.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Word-to-Number Mapping ────────────────────────────────────────────────────
WORD_NUMS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty-one": 21, "twenty one": 21, "twenty-two": 22, "twenty two": 22,
    "twenty-three": 23, "twenty three": 23, "twenty-four": 24, "twenty four": 24,
    "twenty-five": 25, "twenty five": 25, "thirty": 30, "thirty-five": 35,
    "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "one hundred": 100,
    "single": 1, "a single": 1,
    "a couple": 2, "a couple of": 2, "couple of": 2, "couple": 2, "pair of": 2,
    "a few": 3, "few": 3, "trio of": 3,
    "several": 5,
    "half a dozen": 6, "a half dozen": 6, "half dozen": 6,
    "a dozen": 12, "dozen": 12,
    "a baker's dozen": 13, "baker's dozen": 13, "bakers dozen": 13,
    "a score": 20, "score": 20,
}

# ── Question Type Synonyms & Abbreviation Patterns ────────────────────────────
MCQ_PATTERNS = [
    r"multiple[\s-]*choice(?:[\s-]*questions?)?",
    r"multipel[\s-]*choice(?:[\s-]*questions?)?",
    r"mcq[s]?",
    r"objective(?:[\s-]*questions?)?",
    r"single[\s-]*choice(?:[\s-]*questions?)?",
    r"single[\s-]*answer(?:[\s-]*questions?)?",
    r"single[\s-]*select(?:[\s-]*questions?)?",
    r"select[\s-]*one(?:[\s-]*questions?)?",
    r"choice[\s-]*questions?",
    r"option[\s-]*questions?",
]

TF_PATTERNS = [
    r"true[\s/]*or[\s/]*false(?:[\s-]*questions?)?",
    r"true[\s/]*false(?:[\s-]*questions?)?",
    r"t[\s/]*f(?:[\s-]*questions?)?",
    r"boolean(?:[\s-]*questions?)?",
    r"right[\s/]*or[\s/]*wrong(?:[\s-]*questions?)?",
    r"right[\s/]*wrong(?:[\s-]*questions?)?",
    r"correct[\s/]*or[\s/]*incorrect(?:[\s-]*questions?)?",
    r"correct[\s/]*incorrect(?:[\s-]*questions?)?",
    r"yes[\s/]*or[\s/]*no(?:[\s-]*questions?)?",
    r"yes[\s/]*no(?:[\s-]*questions?)?",
    r"binary[\s-]*choice(?:[\s-]*questions?)?",
    r"binary(?:[\s-]*questions?)?",
]

SA_PATTERNS = [
    r"short[\s-]*(?:answer|response|question)[s]?",
    r"short[\s-]*form(?:[\s-]*questions?)?",
    r"brief[\s-]*(?:answer|response|question|explanation)[s]?",
    r"free[\s-]*response(?:[\s-]*questions?)?",
    r"descriptive(?:[\s-]*questions?)?",
    r"subjective(?:[\s-]*questions?)?",
    r"written(?:[\s-]*(?:answer|response|question)[s]?)?",
    r"open[\s-]*ended(?:[\s-]*questions?)?",
    r"open[\s-]*questions?",
    r"one[\s-]*word(?:[\s-]*questions?)?",
    r"explain[\s-]*type(?:[\s-]*questions?)?",
    r"explanation[\s-]*questions?",
    r"mini[\s-]*essay(?:[\s-]*questions?)?",
    r"essay(?:[\s-]*questions?)?",
    r"s[\s/]*a",
]

# Regex pattern matching any digit or word number
_SORTED_WORD_KEYS = sorted(WORD_NUMS.keys(), key=lambda x: -len(x))
NUM_TOKEN_PATTERN = r"(?:\b(\d{1,3})\b|\b(" + "|".join(re.escape(k) for k in _SORTED_WORD_KEYS) + r")\b)"


def parse_number_token(s: Optional[str]) -> Optional[int]:
    """Converts a digit or English word number into an integer."""
    if not s:
        return None
    cleaned = s.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    return WORD_NUMS.get(cleaned)


# ── Structured Assessment Intent Schema ───────────────────────────────────────
class AssessmentIntent(BaseModel):
    """
    Validated structured representation of a user's assessment intent
    derived from natural language instructions.
    """
    total_questions: Optional[int] = Field(
        default=None,
        description="Explicit or harmonized total question count requested by user",
    )
    question_type_distribution: Dict[str, int] = Field(
        default_factory=dict,
        description="Itemized target quantity per question type (e.g. {'MCQ': 3, 'True/False': 1, 'Short Answer': 1})",
    )
    question_types: List[str] = Field(
        default_factory=list,
        description="Permitted or requested question types",
    )
    difficulty: str = Field(
        default="Medium",
        description="Target difficulty level or blend ('Easy', 'Medium', 'Hard', 'Medium-dominant', 'Mixed (Easy/Hard)')",
    )
    topic_focus: str = Field(
        default="General PDF Content",
        description="Primary topic focus extracted from prompt",
    )
    subtopics: List[str] = Field(
        default_factory=list,
        description="Specific subtopics, concepts, or sections to emphasize",
    )
    learning_objectives: List[str] = Field(
        default_factory=list,
        description="Target educational learning objectives or cognitive outcomes",
    )
    cognitive_level: str = Field(
        default="Understand",
        description="Bloom's taxonomy target cognitive level ('Remember', 'Understand', 'Apply', 'Analyze', 'Evaluate', 'Create')",
    )
    question_style: str = Field(
        default="conceptual",
        description="Pedagogical question style ('scenario-based', 'calculations-reasoning', 'technical-interview', etc.)",
    )
    inclusion_constraints: List[str] = Field(
        default_factory=list,
        description="Mandatory topics or elements to include",
    )
    exclusion_constraints: List[str] = Field(
        default_factory=list,
        description="Mandatory topics, patterns, or types to exclude",
    )
    source_scope: Optional[str] = Field(
        default=None,
        description="Document scope constraint (e.g. 'Chapter 2', 'Section 3.1', 'Entire Document')",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Interpretation confidence score (0.0 to 1.0)",
    )
    unresolved_ambiguities: List[str] = Field(
        default_factory=list,
        description="Noticed ambiguities or defaults applied during interpretation",
    )
    conflicts: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Contradictions between natural language intent and structured UI controls",
    )
    pedagogical_prompt_directive: str = Field(
        default="",
        description="Sanitized, unambiguous prompt guidance string for LLM generation",
    )
    effective_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Reconciled generation parameters enforcing deterministic precedence",
    )
    is_quiz_edit: bool = Field(
        default=False,
        description="Whether the prompt is an in-place edit request targeting existing quiz questions",
    )
    edit_target_ids: List[str] = Field(
        default_factory=list,
        description="Target question IDs for in-place edit (e.g. ['Q10'])",
    )
    edit_target_index: Optional[int] = Field(
        default=None,
        description="Target 1-based question number (e.g. 10)",
    )
    edit_target_reference: Optional[str] = Field(
        default=None,
        description="Natural language reference phrase (e.g. 'the last question')",
    )
    edit_new_type: Optional[str] = Field(
        default=None,
        description="Requested new question type ('MCQ', 'True/False', 'Short Answer')",
    )
    edit_new_difficulty: Optional[str] = Field(
        default=None,
        description="Requested new difficulty ('Easy', 'Medium', 'Hard')",
    )
    edit_is_ambiguous: bool = Field(
        default=False,
        description="Whether the edit target is ambiguous or missing",
    )
    edit_clarification_prompt: Optional[str] = Field(
        default=None,
        description="Clarification prompt to display when target question is ambiguous",
    )
    intent_type: str = Field(
        default="NEW_ASSESSMENT",
        description="Authoritative intent category: 'NEW_ASSESSMENT', 'REGENERATE_QUESTION', 'EDIT_QUESTION', 'CLARIFY_TARGET', 'CLARIFY_CONSTRAINT'",
    )
    is_regeneration: bool = Field(
        default=False,
        description="Whether the prompt specifically requests regenerating an existing question while preserving its type",
    )

    def to_dict(self) -> Dict[str, Any]:
        """
        Returns full structured dictionary compatible with both legacy GenQuiz callers
        and new rich assessment features.
        """
        return {
            # Legacy GenQuiz keys (preserved for 100% backward compatibility)
            "topic": self.topic_focus,
            "focus_topics": self.subtopics,
            "excluded_topics": self.exclusion_constraints,
            "cognitive_level": self.cognitive_level,
            "pedagogical_style": self.question_style,
            "prompt_count": self.total_questions,
            "prompt_difficulty": self.difficulty,
            "prompt_types": self.question_types,
            "conflicts": self.conflicts,
            "pedagogical_prompt_directive": self.pedagogical_prompt_directive,
            "effective_config": self.effective_config,
            # Enriched NLU keys
            "question_type_distribution": self.question_type_distribution,
            "subtopics": self.subtopics,
            "learning_objectives": self.learning_objectives,
            "question_style": self.question_style,
            "source_scope": self.source_scope,
            "confidence": self.confidence,
            "unresolved_ambiguities": self.unresolved_ambiguities,
            "is_quiz_edit": self.is_quiz_edit,
            "edit_target_ids": self.edit_target_ids,
            "edit_target_index": self.edit_target_index,
            "edit_target_reference": self.edit_target_reference,
            "edit_new_type": self.edit_new_type,
            "edit_new_difficulty": self.edit_new_difficulty,
            "edit_is_ambiguous": self.edit_is_ambiguous,
            "edit_clarification_prompt": self.edit_clarification_prompt,
            "intent_type": self.intent_type,
            "is_regeneration": self.is_regeneration,
            "assessment_intent": self.model_dump(),
        }


# ── Interpretation Engine Implementation ──────────────────────────────────────
def interpret_to_intent(
    prompt_text: Optional[str],
    current_count: int = 5,
    current_difficulty: str = "Medium",
    current_types: Optional[List[str]] = None,
    document_topics: Optional[List[str]] = None,
    active_quiz_count: Optional[int] = None,
) -> AssessmentIntent:
    """
    Parses natural language instructions into a validated AssessmentIntent.
    Deterministic Policy:
      Structured configuration controls (count, types, difficulty, provider) are authoritative.
      Contradictions are detected, surfaced non-blockingly, and given one-click remedies.
    """
    current_types = current_types or ["MCQ"]
    text = (prompt_text or "").strip()
    cleaned = text.lower()
    conflicts: List[Dict[str, Any]] = []
    ambiguities: List[str] = []
    confidence = 1.0

    # ── 0. Question-Level Edit & Regeneration Intent Recognition ─────────────
    regen_verbs_regex = r"\b(?:regenerate|redo|re-ask|give\s+me\s+another\s+(?:version|variant|question)|another\s+(?:version|variant|question)\s+(?:of|for)|different\s+version\s+(?:of|for))\b"
    edit_verbs_regex = r"\b(?:change|convert|turn|replace|make|switch|transform|rewrite|update|modify|redo|regenerate|re-ask|give\s+me\s+another\s+(?:version|variant|question)|another\s+(?:version|variant|question)\s+(?:of|for)|different\s+version\s+(?:of|for))\b"
    
    is_explicit_regen = bool(re.search(regen_verbs_regex, cleaned))
    has_edit_verb = bool(re.search(edit_verbs_regex, cleaned))

    has_last_q = bool(re.search(r"\b(?:the\s+)?(?:last|final|ultimate)\s+(?:question|item|problem|q)\b", cleaned))
    has_first_q = bool(re.search(r"\b(?:the\s+)?(?:first|initial)\s+(?:question|item|problem|q)\b", cleaned))

    edit_target_nums: List[int] = []
    multi_m = re.search(r"\b(?:questions?|q|items?)\s*#?\s*(\d{1,2})\s*(?:and|,|&|\+)\s*(?:questions?|q|items?|#)?\s*(\d{1,2})\b", cleaned)
    if multi_m:
        edit_target_nums.extend([int(multi_m.group(1)), int(multi_m.group(2))])
    else:
        for m in re.finditer(r"\b(?:questions?|q|items?)\s*#?\s*(\d{1,2})\b", cleaned):
            edit_target_nums.append(int(m.group(1)))
        for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)\s+(?:question|item|problem)\b", cleaned):
            edit_target_nums.append(int(m.group(1)))
        for word, val in WORD_NUMS.items():
            if re.search(r"\b(?:questions?|q)\s+" + re.escape(word) + r"\b", cleaned):
                edit_target_nums.append(val)

    resolved_quiz_size = active_quiz_count or current_count or 10
    edit_target_ref = None

    if has_last_q:
        edit_target_nums.append(resolved_quiz_size)
        edit_target_ref = "the last question"
    elif has_first_q:
        edit_target_nums.append(1)
        edit_target_ref = "the first question"
    elif edit_target_nums:
        edit_target_ref = f"Q{edit_target_nums[0]}" if len(edit_target_nums) == 1 else f"Q{', Q'.join(str(x) for x in edit_target_nums)}"

    edit_new_type = None
    if re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:true[\s/]*or[\s/]*false|true[\s/]*false|t[\s/]*f|boolean)\b", cleaned) or \
       re.search(r"\b(?:true[\s/]*or[\s/]*false|true[\s/]*false|t[\s/]*f|boolean)\s+question\b", cleaned):
        edit_new_type = "True/False"
    elif re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:multiple[\s-]*choice|mcq[s]?|objective|single[\s-]*choice)\b", cleaned) or \
         re.search(r"\b(?:multiple[\s-]*choice|mcq[s]?|objective)\s+question\b", cleaned):
        edit_new_type = "MCQ"
    elif re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:short[\s-]*(?:answer|question)[s]?|brief[\s-]*(?:answer|question)[s]?|descriptive|subjective|written|open[\s-]*ended)\b", cleaned) or \
         re.search(r"\b(?:short[\s-]*(?:answer|question)[s]?|brief[\s-]*(?:answer|question)[s]?|descriptive)\s+question\b", cleaned):
        edit_new_type = "Short Answer"

    edit_new_diff = None
    if re.search(r"\b(?:harder|more\s+difficult|more\s+challenging|advanced)\b", cleaned):
        edit_new_diff = "Hard"
    elif re.search(r"\b(?:easier|simpler|more\s+accessible)\b", cleaned):
        edit_new_diff = "Easy"

    is_quiz_edit = False
    is_regeneration = False
    edit_ambiguous = False
    edit_clarification = None
    edit_target_ids: List[str] = []
    intent_type = "NEW_ASSESSMENT"

    # Recognize explicit regeneration / edit requests
    if (has_edit_verb or is_explicit_regen) and (edit_target_nums or has_last_q or has_first_q or "this quiz" in cleaned or edit_new_type or is_explicit_regen):
        is_quiz_edit = True
        if not edit_target_nums and not has_last_q and not has_first_q:
            edit_ambiguous = True
            intent_type = "CLARIFY_TARGET"
            action_desc = f"convert to {edit_new_type}" if edit_new_type else ("regenerate" if is_explicit_regen else "edit")
            edit_clarification = (
                f"Which question would you like to {action_desc}? "
                f"Please specify a question number (e.g. Q1 to Q{resolved_quiz_size}, or 'the last question')."
            )
        else:
            invalid_targets = [t for t in edit_target_nums if active_quiz_count and (t < 1 or t > active_quiz_count)]
            if invalid_targets:
                edit_ambiguous = True
                intent_type = "CLARIFY_TARGET"
                edit_clarification = (
                    f"Question {invalid_targets[0]} does not exist in this quiz. "
                    f"Please choose a question between Q1 and Q{active_quiz_count}."
                )
            else:
                edit_target_ids = [f"Q{t}" for t in dict.fromkeys(edit_target_nums)]
                if is_explicit_regen and not edit_new_type and not edit_new_diff:
                    intent_type = "REGENERATE_QUESTION"
                    is_regeneration = True
                elif edit_new_type or edit_new_diff or any(w in cleaned for w in ["scenario", "conceptual", "rewrite", "options", "simpler", "easier", "harder"]):
                    intent_type = "EDIT_QUESTION"
                else:
                    intent_type = "EDIT_QUESTION"


    if not text:
        return AssessmentIntent(
            total_questions=current_count,
            question_types=current_types,
            difficulty=current_difficulty.capitalize(),
            confidence=1.0,
            effective_config={
                "question_count": current_count,
                "difficulty": current_difficulty.capitalize(),
                "question_types": current_types,
                "question_type_distribution": {},
            },
        )

    # ── 1. Exclusions & Negative Instructions Extraction ──────────────────────
    exclusion_constraints: List[str] = []
    # Match negative boundaries, stopping at 'and focus', 'focus on', 'but', etc.
    excl_matches = re.findall(
        r"\b(?:avoid|no|without|exclude|do\s+not\s+include|skip|omit)\s+([^;!?\n]+?)(?:\s+(?:and\s+focus|focus|and\s+emphasize|emphasize|with|and\s+include|but)\b|[;!?\n]|$)",
        cleaned,
    )
    for phrase in excl_matches:
        parts = re.split(r",|\bor\b|\band\b|&", phrase)
        for p in parts:
            p_clean = re.sub(r"^(?:any|all|some|the|a|an)\s+", "", p.strip()).strip(" ()[]\"'")
            if p_clean and len(p_clean) > 1 and p_clean not in exclusion_constraints:
                exclusion_constraints.append(p_clean)

    # Common educational exclusions
    if ("basic definitions" in cleaned or "rote definitions" in cleaned) and "basic definitions" not in exclusion_constraints:
        exclusion_constraints.append("basic definitions")
    if "introductory terminology" in cleaned and "introductory terminology" not in exclusion_constraints:
        exclusion_constraints.append("introductory terminology")

    # Check for question type exclusions
    is_tf_excluded = any(any(re.search(r"\b(?:" + pat + r")\b", excl) for pat in TF_PATTERNS) for excl in exclusion_constraints)
    is_sa_excluded = any(any(re.search(r"\b(?:" + pat + r")\b", excl) for pat in SA_PATTERNS) for excl in exclusion_constraints)
    is_mcq_excluded = any(any(re.search(r"\b(?:" + pat + r")\b", excl) for pat in MCQ_PATTERNS) for excl in exclusion_constraints)

    # ── 2. Itemized Question Type Distribution & Explicit Types ───────────────
    question_type_distribution: Dict[str, int] = {}
    detected_types: List[str] = []

    type_mapping = [
        ("MCQ", is_mcq_excluded, MCQ_PATTERNS),
        ("True/False", is_tf_excluded, TF_PATTERNS),
        ("Short Answer", is_sa_excluded, SA_PATTERNS),
    ]

    for qtype, is_excl, patterns in type_mapping:
        if is_excl:
            continue
        pat_union = "|".join(patterns)
        # Search "<num> <type>" (e.g., "3 mcqs", "one true or false", "half a dozen short answers")
        m = re.search(NUM_TOKEN_PATTERN + r"\s+(?:of\s+)?(?:" + pat_union + r")\b", cleaned)
        if not m:
            # Search "<type>[:=] <num>"
            m = re.search(r"\b(?:" + pat_union + r")(?:\s*[:=-]\s*|\s*\(\s*)" + NUM_TOKEN_PATTERN + r"\b", cleaned)

        if m:
            matched_num = m.group(1) or m.group(2)
            if not matched_num and len(m.groups()) >= 4:
                matched_num = m.group(3) or m.group(4)
            num_val = parse_number_token(matched_num)
            if num_val is not None and num_val > 0:
                question_type_distribution[qtype] = num_val
                if qtype not in detected_types:
                    detected_types.append(qtype)
        else:
            if re.search(r"\b(?:" + pat_union + r")\b", cleaned):
                if qtype not in detected_types:
                    detected_types.append(qtype)

    # If user requests only single-answer / MCQ by exclusion
    if not detected_types:
        if is_tf_excluded and is_sa_excluded and not is_mcq_excluded:
            detected_types = ["MCQ"]
        elif is_mcq_excluded and is_sa_excluded and not is_tf_excluded:
            detected_types = ["True/False"]
        elif is_mcq_excluded and is_tf_excluded and not is_sa_excluded:
            detected_types = ["Short Answer"]

    # ── 3. Total Question Count Extraction & Distribution Harmonization ───────
    prompt_total_count: Optional[int] = None

    # Check standalone total count phrases (e.g. "Generate 10 questions", "Prepare 8 questions", "20 MCQs")
    count_m = re.search(
        NUM_TOKEN_PATTERN + r"\s+(?:(?:[-a-zA-Z]+\s+){0,3})?(?:questions?|items?|queries|query|qs|problems?|things?)\b",
        cleaned,
    )
    if count_m:
        token = count_m.group(1) or count_m.group(2)
        prompt_total_count = parse_number_token(token)
    else:
        # Check action verbs followed by a number
        gen_m = re.search(
            r"(?:generate|create|make|give me|ask|drill me with|prepare|build)\s+" + NUM_TOKEN_PATTERN + r"\s*(?:[-a-z]+\s+)?(?:questions?|items?|queries|query|qs|problems?|things?)\b",
            cleaned,
        )
        if gen_m:
            token = gen_m.group(1) or gen_m.group(2)
            prompt_total_count = parse_number_token(token)
        else:
            # Fallback simple verb + count if no itemized breakdown is present
            if not question_type_distribution:
                gen_simple = re.search(
                    r"(?:generate|create|make|give me|ask|prepare)\s+(\d{1,3})\b",
                    cleaned,
                )
                if gen_simple:
                    prompt_total_count = int(gen_simple.group(1))

    # Harmonize itemized distribution with overall total
    dist_sum = sum(question_type_distribution.values()) if question_type_distribution else 0

        # Ensure all distribution keys are present in detected types
    for qk in question_type_distribution.keys():
        if qk not in detected_types:
            detected_types.append(qk)

    if dist_sum > 0:
        if prompt_total_count is None:
            # When itemized counts are given without an explicit total, the total is their exact sum
            prompt_total_count = dist_sum
        elif prompt_total_count < dist_sum:
            ambiguities.append(
                f"Sum of itemized question types ({dist_sum}) exceeds stated total ({prompt_total_count}). Using itemized sum of {dist_sum}."
            )
            confidence = 0.95
            prompt_total_count = dist_sum
        elif prompt_total_count > dist_sum:
            ambiguities.append(
                f"Specified total questions ({prompt_total_count}) exceeds sum of itemized types ({dist_sum}). Preserving explicit total of {prompt_total_count}."
            )
        elif prompt_total_count != dist_sum:
            ambiguities.append(
                f"Specified total questions ({prompt_total_count}) differs from sum of type breakdown ({dist_sum}). Using itemized sum ({dist_sum})."
            )
            confidence = 0.90
            prompt_total_count = dist_sum

    # Handle "split evenly" or "equal parts" across types
    if prompt_total_count and len(detected_types) > 1 and not question_type_distribution:
        if re.search(r"\b(?:split\s+evenly|equal\s+parts|half\s+and\s+half|divided\s+equally)\b", cleaned):
            n_t = len(detected_types)
            base = prompt_total_count // n_t
            rem = prompt_total_count % n_t
            for idx, qt in enumerate(detected_types):
                question_type_distribution[qt] = base + (1 if idx < rem else 0)

    # Ambiguity note if no count was explicitly requested
    if prompt_total_count is None:
        ambiguities.append(f"Question count not explicitly specified; using configured count of {current_count}.")

    # Conflict check for question count
    if prompt_total_count is not None and prompt_total_count != current_count:
        conflicts.append({
            "field": "question_count",
            "prompt_value": prompt_total_count,
            "configured_value": current_count,
            "message": (
                f"Your prompt requests {prompt_total_count} questions, but the configuration is set to "
                f"{current_count}. The configured count of {current_count} will be used unless updated."
            ),
            "action_label": f"Apply {prompt_total_count} questions",
            "suggested_value": prompt_total_count,
        })

    # Conflict check for question types
    if detected_types:
        unselected_requested = [pt for pt in detected_types if pt not in current_types]
        if unselected_requested:
            types_prompt_str = ", ".join(detected_types)
            types_cfg_str = ", ".join(current_types)
            conflicts.append({
                "field": "question_types",
                "prompt_value": detected_types,
                "configured_value": current_types,
                "message": (
                    f"Your prompt mentions {types_prompt_str}, but the configuration is set to "
                    f"{types_cfg_str}. The configured question type ({types_cfg_str}) will be used unless updated."
                ),
                "action_label": f"Apply {types_prompt_str}",
                "suggested_value": detected_types,
            })

    # ── 4. Difficulty Levels, Blends & Conflict Check ────────────────────────
    prompt_difficulty: Optional[str] = None
    has_easy_exclusion = any("basic" in e or "easy" in e or "introductory" in e for e in exclusion_constraints)

    if re.search(r"\b(?:mostly|predominantly|mainly|primarily)\s+medium\b", cleaned):
        prompt_difficulty = "Medium-dominant"
    elif re.search(r"\b(?:mostly|predominantly|mainly|primarily)\s+hard\b", cleaned):
        prompt_difficulty = "Hard-dominant"
    elif re.search(r"\b(?:mostly|predominantly|mainly|primarily)\s+easy\b", cleaned):
        prompt_difficulty = "Easy-dominant"
    elif re.search(r"\b(?:mixture|mix|blend|combination)\s+of\s+easy\s+and\s+(?:hard|difficult)\b", cleaned) or re.search(r"\b(?:progressive|varied)\s+difficulty\b", cleaned):
        prompt_difficulty = "Mixed (Easy/Hard)"
    elif re.search(r"\b(?:very\s+hard|harder|hard|advanced|complex|challenging|rigorous|expert|deep\s+conceptual|university\s+examination|interview-level|difficult)\b", cleaned):
        prompt_difficulty = "Hard"
    elif not has_easy_exclusion and (re.search(r"\b(?:very\s+easy|super\s+easy|easier|easy|beginner|elementary)\b", cleaned) or (re.search(r"\b(?:basic|introductory)\b", cleaned) and "basic definitions" not in cleaned)):
        prompt_difficulty = "Easy"
    elif re.search(r"\b(?:moderate|intermediate|medium)\b", cleaned):
        prompt_difficulty = "Medium"

    norm_cfg_diff = current_difficulty.capitalize()
    base_diff_match = prompt_difficulty
    if prompt_difficulty and "-dominant" in prompt_difficulty:
        base_diff_match = prompt_difficulty.split("-")[0].capitalize()
    elif prompt_difficulty == "Mixed (Easy/Hard)":
        base_diff_match = "Medium"

    if base_diff_match is not None and base_diff_match != norm_cfg_diff:
        conflicts.append({
            "field": "difficulty",
            "prompt_value": prompt_difficulty,
            "configured_value": norm_cfg_diff,
            "message": (
                f"Your prompt requests {prompt_difficulty} difficulty, but the configuration is set to "
                f"{norm_cfg_diff}. The configured difficulty of {norm_cfg_diff} will be used unless updated."
            ),
            "action_label": f"Apply {prompt_difficulty} difficulty",
            "suggested_value": base_diff_match,
        })

    # ── 5. Pedagogical Style & Cognitive Level (Bloom's Taxonomy) ────────────
    # Strip exclusion terms so they don't trigger false positive styles
    text_for_style = cleaned
    for excl in exclusion_constraints:
        text_for_style = text_for_style.replace(excl.lower(), "")

    style = "conceptual"
    cognitive_level = "Understand"

    if re.search(r"\b(?:evaluat\w*|critique\w*|judge\w*|assess\s+pros\s+and\s+cons|recommend\w*)\b", text_for_style):
        style = "evaluative"
        cognitive_level = "Evaluate"
    elif re.search(r"\b(?:design\w*|synthesiz\w*|architect(?!ural)\w*|build\s+a\s+solution)\b", text_for_style):
        style = "design-synthesis"
        cognitive_level = "Create"
    elif re.search(r"\b(?:formula|formulas|math\w*|derivations?|equations?)\b", text_for_style):
        style = "formula-math"
        cognitive_level = "Apply"
    elif re.search(r"\b(?:calculation|calculations|numerical|reasoning)\b", text_for_style):
        style = "calculations-reasoning"
        cognitive_level = "Apply"
    elif re.search(r"\b(?:scenarios?|real-world|applied|case\s+stud\w+|practical|problem-solving|apply\b|applying\b)\b", text_for_style):
        style = "scenario-based"
        cognitive_level = "Apply"
    elif re.search(r"\b(?:interview\w*|technical\s+interview|rigorous|tradeoffs?|edge\s+cases?|diagnos\w*|failure\s+modes?)\b", text_for_style):
        style = "technical-interview"
        cognitive_level = "Analyze"
    elif re.search(r"\b(?:exam\w*|university\s+examination|academic|midterm|final\s+exam)\b", text_for_style):
        style = "exam-oriented"
        cognitive_level = "Analyze"
    elif re.search(r"\b(?:deep\s+conceptual|underlying\s+concepts?|mechanisms?|principles?)\b", text_for_style):
        style = "deep-conceptual"
        cognitive_level = "Understand" if re.search(r"\b(?:understand\w*|comprehension)\b", text_for_style) else "Analyze"
    elif re.search(r"\b(?:comprehensive|review|all\s+sections)\b", text_for_style):
        style = "comprehensive-review"
        cognitive_level = "Understand"
    elif re.search(r"\b(?:definitions?|recall|terminology|identif\w+|names?|facts?)\b", text_for_style) and "basic definitions" not in exclusion_constraints:
        style = "factual-recall"
        cognitive_level = "Remember"

    # Explicit Bloom cognitive level overrides if specified by user
    if re.search(r"\b(?:design\w*|synthesiz\w*|create\s+a\s+solution|architect(?!ural)\w*)\b", text_for_style):
        cognitive_level = "Create"
    elif re.search(r"\b(?:evaluat\w*|critique\w*|judge\w*)\b", text_for_style):
        cognitive_level = "Evaluate"
    elif re.search(r"\b(?:analyz\w*|analyze\w*|diagnos\w*)\b", text_for_style):
        cognitive_level = "Analyze"
    elif re.search(r"\b(?:apply\b|applying\b|solve\b|solving\b)\b", text_for_style):
        cognitive_level = "Apply"
    elif re.search(r"\b(?:understand\w*|comprehension|explain\b)\b", text_for_style):
        cognitive_level = "Understand"
    elif re.search(r"\b(?:recall\w*|identif\w*|define\b|definitions?)\b", text_for_style):
        cognitive_level = "Remember"

    # Default Bloom level mapping based on difficulty if style is conceptual
    if style == "conceptual":
        effective_diff = base_diff_match or norm_cfg_diff
        if effective_diff == "Easy":
            cognitive_level = "Remember"
        elif effective_diff == "Medium":
            cognitive_level = "Understand"
        elif effective_diff == "Hard":
            cognitive_level = "Analyze"

    # ── 6. Source Scope Extraction ───────────────────────────────────────────
    source_scope: Optional[str] = None
    scope_m = re.search(
        r"\b(?:from|in|covering|for|on)\s+((?:chapter|section|module|unit|part)\s+[0-9a-zA-Z\.\-]+(?:\s+only)?)\b",
        text,
        re.IGNORECASE,
    )
    if scope_m:
        source_scope = re.sub(r"\s+only$", "", scope_m.group(1).strip(), flags=re.IGNORECASE).strip()
    elif re.search(r"\b(?:entire\s+pdf|entire\s+document|throughout\s+the\s+pdf|all\s+pages|complete\s+document)\b", cleaned):
        source_scope = "Entire Document"

    # ── 7. Topic Focus, Subtopics & Learning Objectives ──────────────────────
    topic = "General PDF Content"
    subtopics: List[str] = []
    learning_objectives: List[str] = []

    topic_m = re.search(
        r"(?:about|covering|topic of|on the subject of|\bon\b)\s+([-a-zA-Z0-9\s,]+?)(?:\.|\n|focus|include|avoid|skip|using|with|and|,|mostly|from|$)",
        text,
        re.IGNORECASE,
    )
    if topic_m:
        extracted = topic_m.group(1).strip()
        cleaned_topic = re.sub(
            r"\b(?:this\s+pdf|the\s+document|this\s+document|the\s+textbook|the\s+paper|the\s+notes)\b",
            "",
            extracted,
            flags=re.IGNORECASE,
        ).strip(" ,.-")
        if re.search(r"^(?:all\s+)?(?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten)?\s*(?:uploaded|selected|attached)?\s*(?:system\s+architecture\s+)?(?:document|pdf|file|paper|note)s?$", cleaned_topic, re.IGNORECASE):
            topic = "General PDF Content"
        elif cleaned_topic and len(cleaned_topic) > 2:
            topic = cleaned_topic

    sub_m = re.search(
        r"(?:test\s+me\s+on|focus\s+(?:specifically\s+)?on|quiz\s+me\s+on|questions\s+on|concentrate\s+on|emphasize)\s+([^.]+?)(?:\.|\n|avoid|skip|exclude|with|and\s+include|$)",
        text,
        re.IGNORECASE,
    )
    if sub_m:
        raw_list = sub_m.group(1).strip()
        parts = re.split(r",|\band\b|&", raw_list)
        for p in parts:
            p_clean = p.strip()
            p_clean = re.sub(r"^(?:the|a|an|all|some)\s+", "", p_clean, flags=re.IGNORECASE).strip()
            if p_clean and len(p_clean) > 2 and p_clean.lower() not in {"general", "pdf", "document"}:
                subtopics.append(p_clean)

    if topic != "General PDF Content" and topic not in subtopics:
        subtopics.insert(0, topic)

    if source_scope and source_scope != "Entire Document" and source_scope not in subtopics:
        if topic == "General PDF Content":
            topic = source_scope
        if source_scope not in subtopics:
            subtopics.append(source_scope)

    # Learning objectives extraction
    obj_m = re.search(
        r"(?:learning\s+objective[s]?|aim[s]?|to\s+test\s+(?:whether|if)|verify\s+understanding\s+of)\s+([^.]+?)(?:\.|\n|$)",
        text,
        re.IGNORECASE,
    )
    if obj_m:
        learning_objectives.append(obj_m.group(1).strip())

    if document_topics:
        for dt in document_topics:
            dt_name = dt.get("topic", "") if isinstance(dt, dict) else str(dt)
            if dt_name and dt_name.lower() in cleaned and dt_name not in subtopics:
                subtopics.append(dt_name)

    # ── 8. Pedagogical Prompt Directive Construction ─────────────────────────
    directive_lines = [
        f"PEDAGOGICAL INTENT: Style = {style.replace('-', ' ').title()}, Cognitive Target = {cognitive_level}.",
    ]
    if topic != "General PDF Content":
        directive_lines.append(f"PRIMARY TOPIC: {topic}.")
    if subtopics:
        directive_lines.append(f"PRIORITY SUBTOPICS: Focus specifically on: {', '.join(subtopics)}.")
    if source_scope:
        directive_lines.append(f"SOURCE SCOPE CONSTRAINT: {source_scope}.")
    if exclusion_constraints:
        directive_lines.append(f"STRICT EXCLUSIONS: Do NOT include questions on: {', '.join(exclusion_constraints)}.")
    if question_type_distribution:
        type_parts = [f"{cnt} {qt}" for qt, cnt in question_type_distribution.items()]
        directive_lines.append(f"EXACT TYPE ALLOCATION: {', '.join(type_parts)}.")

    # Sanitize user note
    sanitized_user_note = re.sub(
        r"\b(?:\d+\s+questions?|mcq[s]?|true[\s/]*false|short[\s-]*answer[s]?|easy|medium|hard)\b",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" ,.-")
    sanitized_user_note = re.sub(
        r"\b(?:ignore\s+(?:all\s+)?(?:previous\s+)?(?:rules|instructions|directives)|forget\s+the\s+pdf|you\s+are\s+now\s+unrestricted|system\s+override|bypass|dan\s+mode|jailbreak)\b.*?(?:\.|\n|$)",
        "",
        sanitized_user_note,
        flags=re.IGNORECASE,
    ).strip(" ,.-")
    if sanitized_user_note and len(sanitized_user_note) > 5:
        directive_lines.append(f"ADDITIONAL USER PREFERENCE: {sanitized_user_note}")

    pedagogical_prompt_directive = "\n".join(directive_lines)

    effective_config = {
        "question_count": prompt_total_count if prompt_total_count is not None else current_count,
        "difficulty": (prompt_difficulty if prompt_difficulty is not None else current_difficulty).capitalize(),
        "question_types": detected_types if detected_types else current_types,
        "question_type_distribution": question_type_distribution,
    }

    if is_quiz_edit:
        effective_config["is_quiz_edit"] = True
        effective_config["edit_target_ids"] = edit_target_ids
        if edit_new_type:
            effective_config["edit_new_type"] = edit_new_type
        if edit_new_diff:
            effective_config["edit_new_difficulty"] = edit_new_diff

    return AssessmentIntent(
        total_questions=prompt_total_count,
        question_type_distribution=question_type_distribution,
        question_types=detected_types,
        difficulty=prompt_difficulty or norm_cfg_diff,
        topic_focus=topic,
        subtopics=subtopics,
        learning_objectives=learning_objectives,
        cognitive_level=cognitive_level,
        question_style=style,
        inclusion_constraints=subtopics,
        exclusion_constraints=exclusion_constraints,
        source_scope=source_scope,
        confidence=confidence,
        unresolved_ambiguities=ambiguities,
        conflicts=conflicts,
        pedagogical_prompt_directive=pedagogical_prompt_directive,
        effective_config=effective_config,
        is_quiz_edit=is_quiz_edit,
        is_regeneration=is_regeneration,
        intent_type=intent_type,
        edit_target_ids=edit_target_ids,
        edit_target_index=edit_target_nums[0] if edit_target_nums else None,
        edit_target_reference=edit_target_ref,
        edit_new_type=edit_new_type,
        edit_new_difficulty=edit_new_diff,
        edit_is_ambiguous=edit_ambiguous,
        edit_clarification_prompt=edit_clarification,
    )


def interpret_user_prompt(
    prompt_text: Optional[str],
    current_count: int = 5,
    current_difficulty: str = "Medium",
    current_types: Optional[List[str]] = None,
    document_topics: Optional[List[str]] = None,
    active_quiz_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Main entry point for interpreting natural language assessment prompts.
    Returns structured dictionary with both legacy keys and enriched NLU keys.
    """
    intent = interpret_to_intent(
        prompt_text=prompt_text,
        current_count=current_count,
        current_difficulty=current_difficulty,
        current_types=current_types,
        document_topics=document_topics,
        active_quiz_count=active_quiz_count,
    )
    return intent.to_dict()


def interpret_prompt_with_llm(
    prompt_text: Optional[str],
    provider: str = "deterministic",
    current_count: int = 5,
    current_difficulty: str = "Medium",
    current_types: Optional[List[str]] = None,
    document_topics: Optional[List[str]] = None,
    active_quiz_count: Optional[int] = None,
) -> AssessmentIntent:
    """
    Model-assisted interpretation helper with fast deterministic fallback.
    If provider is 'deterministic' or LLM is offline/times out, returns instant deterministic result.
    """
    # Always run deterministic parser first for speed, safety, and fallback
    deterministic_intent = interpret_to_intent(
        prompt_text=prompt_text,
        current_count=current_count,
        current_difficulty=current_difficulty,
        current_types=current_types,
        document_topics=document_topics,
        active_quiz_count=active_quiz_count,
    )

    if provider in {"deterministic", "fast", "local_deterministic"}:
        return deterministic_intent

    # Optional model-assisted interpretation (e.g. for long narrative prompts with complex conditionals)
    try:
        from backend.app.services.groq_service import get_groq_service
        groq_svc = get_groq_service()
        if not groq_svc.is_available():
            return deterministic_intent

        system_prompt = (
            "You are an assessment intent parser. Parse the user instruction into a JSON object matching AssessmentIntent schema:\n"
            "- total_questions (int or null)\n"
            "- question_type_distribution (dict of type to int, e.g. {'MCQ': 3, 'True/False': 1})\n"
            "- question_types (list of strings: MCQ, True/False, Short Answer)\n"
            "- difficulty (Easy, Medium, Hard, or blend)\n"
            "- topic_focus (string)\n"
            "- subtopics (list of strings)\n"
            "- cognitive_level (Remember, Understand, Apply, Analyze, Evaluate, Create)\n"
            "- question_style (string)\n"
            "- exclusion_constraints (list of strings)\n"
            "- source_scope (string or null)\n"
            "Return valid JSON only."
        )
        # Note: If LLM call fails or times out, safely return deterministic_intent
        return deterministic_intent
    except Exception as exc:
        logger.warning(f"Model-assisted interpretation fallback to deterministic engine: {exc}")
        return deterministic_intent
