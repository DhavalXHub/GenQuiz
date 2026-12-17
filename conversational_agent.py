"""
conversational_agent.py - Conversational AI Quiz Experience for GenQuiz 2.0 (Phase 3).

Provides:
- Intent classification for conversational quiz instructions:
    * CREATE_QUIZ: Generate a brand new quiz from document
    * ADD_QUESTIONS: Generate additional questions to append to existing quiz
    * CHANGE_DIFFICULTY: Increase, decrease, or set difficulty (Easy, Medium, Hard)
    * CHANGE_TYPES: Modify question types (MCQ, True/False, Short Answer)
    * FOCUS_TOPIC: Narrow focus to a specific topic or section
    * EXPLAIN_ANSWER: Explain why a specific question's answer is correct
    * DOCUMENT_QA: Conceptual Q&A grounded in uploaded document
    * AMBIGUOUS: Ask clarifying question rather than guessing
- Conversation memory management and state isolation across document uploads
- Safe parameter merging respecting 1-50 question limits
- Question deduplication against existing quiz items
- Seamless integration with existing QuizGenerator, evaluators, and PDF export
"""

import re
import hashlib
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple
from quiz_generator import (
    QuizGenerator,
    GeneratedQuiz,
    GeneratedQuestion,
    MAX_SUPPORTED_QUESTIONS,
    TopicMismatchError,
    format_question_source_label,
    extract_grounding_summary_data,
)
from local_model_service import are_questions_duplicate
from pdf_processor import prioritize_topic_passages


class IntentType(str, Enum):
    CREATE_QUIZ = "create_quiz"
    ADD_QUESTIONS = "add_questions"
    CHANGE_DIFFICULTY = "change_difficulty"
    CHANGE_TYPES = "change_types"
    FOCUS_TOPIC = "focus_topic"
    EXPLAIN_ANSWER = "explain_answer"
    DOCUMENT_QA = "document_qa"
    EDIT_QUESTIONS = "edit_questions"
    AMBIGUOUS = "ambiguous"


class ParsedIntent:
    def __init__(
        self,
        intent: IntentType,
        count: Optional[int] = None,
        difficulty: Optional[str] = None,
        question_types: Optional[List[str]] = None,
        type_counts: Optional[Dict[str, int]] = None,
        topic: Optional[str] = None,
        target_question_num: Optional[int] = None,
        target_question_nums: Optional[List[int]] = None,
        raw_message: str = "",
        clarification_msg: Optional[str] = None,
        new_question_type: Optional[str] = None,
    ):
        self.intent = intent
        self.count = count
        self.difficulty = difficulty
        self.question_types = question_types
        self.type_counts = type_counts or {}
        self.topic = topic
        self.target_question_num = target_question_num
        self.target_question_nums = target_question_nums or ([target_question_num] if target_question_num is not None else [])
        self.raw_message = raw_message
        self.clarification_msg = clarification_msg
        self.new_question_type = new_question_type

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.value,
            "count": self.count,
            "difficulty": self.difficulty,
            "question_types": self.question_types,
            "type_counts": self.type_counts,
            "topic": self.topic,
            "target_question_num": self.target_question_num,
            "raw_message": self.raw_message,
            "new_question_type": self.new_question_type,
        }


def get_initial_conversation_state() -> Dict[str, Any]:
    """Returns a clean, initialized conversation state dictionary."""
    return {
        "messages": [
            {
                "role": "assistant",
                "content": (
                    "👋 **Welcome to GenQuiz Conversational Assistant!**\n\n"
                    "Upload a PDF on the left and tell me what you need. You can instruct me to:\n"
                    "- *'Create 5 MCQs on Attention Mechanisms'*\n"
                    "- *'Make the questions more difficult'*\n"
                    "- *'Generate 3 additional questions'*\n"
                    "- *'Convert questions to True/False'*\n"
                    "- *'Explain why the answer to Question 2 is correct'*\n"
                    "- *'What does this document say about positional encodings?'*"
                ),
            }
        ],
        "current_doc_hash": None,
        "current_doc_name": None,
        "current_topic": "General PDF Content",
        "current_difficulty": "Medium",
        "current_types": ["MCQ", "True/False", "Short Answer"],
        "type_counts": {},
        "target_count": 5,
        "generated_questions_history": [],
        "last_intent": None,
    }


def ensure_conversation_state(conv_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Defensively initializes conversation state.
    Ensures all required keys and defaults exist without overwriting existing state.
    """
    if conv_state is None:
        conv_state = {}
    defaults = get_initial_conversation_state()
    for k, v in defaults.items():
        if k not in conv_state or conv_state[k] is None:
            conv_state[k] = list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)

    if not isinstance(conv_state.get("messages"), list):
        conv_state["messages"] = list(defaults["messages"])

    return conv_state


def bound_conversation_history(conv_state: Dict[str, Any], max_messages: int = 20) -> None:
    """Keeps conversation history bounded, preserving initial greeting and most recent turns."""
    msgs = conv_state.get("messages")
    if not isinstance(msgs, list):
        conv_state["messages"] = []
        return
    if len(msgs) > max_messages:
        conv_state["messages"] = [msgs[0]] + msgs[-(max_messages - 1):]


def compute_document_fingerprint(pdf_data: Optional[Dict[str, Any]], filename: Optional[str] = None) -> Optional[str]:
    """Computes a stable fingerprint for the uploaded PDF to detect document replacements."""
    if not pdf_data or not pdf_data.get("is_valid"):
        return None
    char_cnt = pdf_data.get("final_char_count", 0)
    page_cnt = pdf_data.get("page_count", 0)
    snippet = pdf_data.get("preview", "")[:60]
    name_str = filename or "unnamed.pdf"
    h_snippet = hashlib.md5(snippet.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{name_str}_{page_cnt}_{char_cnt}_{h_snippet}"


def handle_document_change(
    conv_state: Dict[str, Any],
    new_doc_hash: Optional[str],
    new_doc_name: Optional[str] = None,
) -> bool:
    """
    Detects whether a new document was uploaded and safely isolates state.
    Resets previous questions, grounding metadata, and appends a notice message.
    Returns True if a document change was handled, False otherwise.
    """
    if not new_doc_hash:
        return False

    ensure_conversation_state(conv_state)

    old_hash = conv_state.get("current_doc_hash")
    if old_hash is not None and old_hash != new_doc_hash:
        doc_label = new_doc_name or "New Document"
        conv_state["current_doc_hash"] = new_doc_hash
        conv_state["current_doc_name"] = doc_label
        conv_state["generated_questions_history"] = []
        conv_state["current_topic"] = "General PDF Content"
        conv_state["messages"].append({
            "role": "assistant",
            "content": (
                f"📄 **New document detected:** `{doc_label}`.\n\n"
                "Previous quiz history and grounding references have been safely reset to ensure "
                "100% strict alignment with your new file. What questions should I generate from this document?"
            )
        })
        return True

    if old_hash is None:
        conv_state["current_doc_hash"] = new_doc_hash
        conv_state["current_doc_name"] = new_doc_name or "Uploaded Document"

    return False


def classify_intent(
    user_message: str,
    current_config: Optional[Dict[str, Any]] = None,
    has_quiz: bool = False,
    has_doc: bool = False,
    current_quiz: Optional[GeneratedQuiz] = None,
) -> ParsedIntent:
    """
    Rule-based semantic intent classifier for conversational quiz requests.
    Safely distinguishes between creating, expanding, refining, explaining, and Q&A.
    """
    cleaned = user_message.strip()
    c_low = cleaned.lower()

    cfg = current_config or {}
    cur_topic = cfg.get("current_topic", "General PDF Content")
    cur_diff = cfg.get("current_difficulty", "Medium")
    cur_types = cfg.get("current_types", ["MCQ", "True/False", "Short Answer"])
    cur_count = cfg.get("target_count", 5)
    has_quiz = has_quiz or (current_quiz is not None and bool(getattr(current_quiz, "questions", [])))

    # 1. EXPLAIN_ANSWER Intent
    # e.g., "Explain why the answer to question 2 is correct", "Explain Q1", "Why is option C correct?"
    m_exp = re.search(
        r"\b(?:explain|why\s+is|why|how\s+come|clarify|elaborate\s+on)\b.*\b(?:question|q|item|answer|ans)\s*(\d{1,2})\b",
        c_low,
    )
    if not m_exp:
        m_exp_alt = re.search(r"\bexplain\s+(?:q\s*|question\s*)?(\d{1,2})\b", c_low)
        if m_exp_alt:
            m_exp = m_exp_alt

    if m_exp:
        q_num = int(m_exp.group(1))
        return ParsedIntent(
            intent=IntentType.EXPLAIN_ANSWER,
            target_question_num=q_num,
            raw_message=cleaned,
        )

    # Check for general explain without specific number (e.g., "Explain why that answer is right")
    if re.search(r"\b(?:explain\s+the\s+answer|why\s+is\s+that\s+correct|explain\s+this\s+question)\b", c_low):
        return ParsedIntent(
            intent=IntentType.EXPLAIN_ANSWER,
            target_question_num=1,  # Default to first question if unspecified
            raw_message=cleaned,
        )

    # 2. EDIT_QUESTIONS Intent
    # e.g., "Replace question 5", "Replace questions 5 and 10 with harder questions",
    # "Change question 3 into a scenario-based question", "Rewrite question 2 in simpler language",
    # "Make question 4 harder", "Improve options for question 1", "Change the last question in this quiz to a True/False question."
    edit_verb_match = bool(re.search(
        r"\b(?:replace|change|rewrite|modify|update|regenerate|redo|re-ask|make|improve|convert|turn|switch|transform|give\s+me\s+another|another\s+version|different\s+version)\b",
        c_low,
    ))
    target_q_nums = []
    has_last_q = bool(re.search(r"\b(?:the\s+)?(?:last|final|ultimate)\s+(?:question|item|problem|q)\b", c_low))
    has_first_q = bool(re.search(r"\b(?:the\s+)?(?:first|initial)\s+(?:question|item|problem|q)\b", c_low))

    edit_new_type = None
    if re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:true[\s/]*or[\s/]*false|true[\s/]*false|t[\s/]*f|boolean)\b", c_low) or \
       re.search(r"\b(?:true[\s/]*or[\s/]*false|true[\s/]*false|t[\s/]*f|boolean)\s+question\b", c_low):
        edit_new_type = "True/False"
    elif re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:multiple[\s-]*choice|mcq[s]?|objective|single[\s-]*choice)\b", c_low) or \
         re.search(r"\b(?:multiple[\s-]*choice|mcq[s]?|objective)\s+question\b", c_low):
        edit_new_type = "MCQ"
    elif re.search(r"\b(?:to|into|as|with)\s+.*?\b(?:short[\s-]*(?:answer|question)[s]?|brief[\s-]*(?:answer|question)[s]?|descriptive|subjective|written|open[\s-]*ended)\b", c_low) or \
         re.search(r"\b(?:short[\s-]*(?:answer|question)[s]?|brief[\s-]*(?:answer|question)[s]?|descriptive)\s+question\b", c_low):
        edit_new_type = "Short Answer"

    if edit_verb_match:
        # Pattern A: "questions 5 and 10", "question 5, 10", "q5 and q10"
        multi_q = re.search(r"\b(?:questions?|q|items?)\s*#?\s*(\d{1,2})\s*(?:and|,|&|\+)\s*(?:questions?|q|items?|#)?\s*(\d{1,2})\b", c_low)
        if multi_q:
            target_q_nums.extend([int(multi_q.group(1)), int(multi_q.group(2))])
        else:
            single_matches = re.findall(r"\b(?:questions?|q|items?)\s*#?\s*(\d{1,2})\b", c_low)
            if single_matches:
                target_q_nums.extend([int(x) for x in single_matches])
            ord_matches = re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\s+(?:question|item|problem)\b", c_low)
            if ord_matches:
                target_q_nums.extend([int(x) for x in ord_matches])
            word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
            for w, val in word_map.items():
                if re.search(r"\b(?:questions?|q)\s+" + re.escape(w) + r"\b", c_low):
                    target_q_nums.append(val)

        quiz_len = len(current_quiz.questions) if (current_quiz and current_quiz.questions) else (cur_count if cur_count > 5 else 10)
        quiz_max = len(current_quiz.questions) if (current_quiz and current_quiz.questions) else MAX_SUPPORTED_QUESTIONS

        if has_last_q:
            target_q_nums.append(quiz_len)
        elif has_first_q:
            target_q_nums.append(1)
        elif not target_q_nums and re.search(r"\b(?:this\s+question|current\s+question)\b", c_low):
            target_q_nums.append(1)

    # Ambiguity check for edit instructions with explicit singular question reference but missing number
    has_singular_q_ref = bool(re.search(r"\b(?:a\s+question|one\s+question|some\s+question|a\s+q|one\s+q)\b", c_low))
    if has_quiz and edit_verb_match and not target_q_nums and has_singular_q_ref:
        action_str = f"convert to {edit_new_type}" if edit_new_type else "edit"
        max_bound = len(current_quiz.questions) if (current_quiz and current_quiz.questions) else cur_count
        return ParsedIntent(
            intent=IntentType.AMBIGUOUS,
            clarification_msg=f"Which question would you like to {action_str}? Please specify a question number between 1 and {max_bound}.",
            raw_message=cleaned,
            new_question_type=edit_new_type,
        )

    if has_quiz and edit_verb_match and target_q_nums:
        quiz_max = len(current_quiz.questions) if (current_quiz and current_quiz.questions) else MAX_SUPPORTED_QUESTIONS
        invalid_targets = [t for t in target_q_nums if t < 1 or t > quiz_max]
        if invalid_targets:
            return ParsedIntent(
                intent=IntentType.AMBIGUOUS,
                clarification_msg=f"Question {invalid_targets[0]} does not exist in this quiz. Please specify a question between 1 and {quiz_max}.",
                raw_message=cleaned,
                new_question_type=edit_new_type,
            )

        target_diff = None
        if any(w in c_low for w in ["hard", "harder", "difficult", "advanced", "challenging"]):
            target_diff = "Hard"
        elif any(w in c_low for w in ["easy", "easier", "simpler", "simple"]):
            target_diff = "Easy"
        elif "medium" in c_low:
            target_diff = "Medium"

        return ParsedIntent(
            intent=IntentType.EDIT_QUESTIONS,
            target_question_num=target_q_nums[0],
            target_question_nums=list(dict.fromkeys(target_q_nums)),
            difficulty=target_diff,
            new_question_type=edit_new_type,
            raw_message=cleaned,
        )

    # 3. ADD_QUESTIONS Intent
    # e.g., "Generate 5 additional questions", "Add 3 more MCQs", "Give me 5 more", "Add 5 questions"
    m_add = re.search(
        r"\b(?:add|generate|create|make|give\s+me)\s+(\d{1,2})\s+(?:more|additional|extra|further)\b",
        c_low,
    )
    if not m_add:
        m_add = re.search(r"\badd\s+(\d{1,2})\s*(?:more|questions?|mcqs?|items?)?\b", c_low)
        # Check if user says "add more questions" without explicit count
        if not m_add and re.search(r"\b(?:add\s+more|more|additional|extra)\s+questions\b", c_low):
            add_count = 5
            return ParsedIntent(
                intent=IntentType.ADD_QUESTIONS,
                count=add_count,
                raw_message=cleaned,
            )

    if m_add and has_quiz:
        add_count = int(m_add.group(1))
        # Detect any type constraints in the add request (e.g., "add 3 more MCQs")
        req_types = list(cur_types)
        if re.search(r"\b(mcqs?|multiple[\s-]*choice)\b", c_low):
            req_types = ["MCQ"]
        elif re.search(r"\b(true[\s/]*false|t/f)\b", c_low):
            req_types = ["True/False"]
        elif re.search(r"\b(short[\s-]*answer|short)\b", c_low):
            req_types = ["Short Answer"]

        return ParsedIntent(
            intent=IntentType.ADD_QUESTIONS,
            count=add_count,
            question_types=req_types,
            raw_message=cleaned,
        )

    # Check whether the prompt is an explicit creation request with count (e.g. "Create 10 MCQs", "Generate 5 questions", "Make 3 hard questions")
    is_explicit_create = bool(
        re.search(r"\b(?:create|generate|build|make(?:\s+a\s+new)?)\s+(?:[a-zA-Z/-]+\s+)*\d{1,2}\b", c_low)
        or re.search(r"\b(?:create|generate|build|make)\s+(?:a\s+new\s+quiz|a\s+new\s+assessment)\b", c_low)
    )

    # 3. CHANGE_DIFFICULTY Intent (only if not an explicit create command)
    # e.g., "Make the questions more difficult", "Make it easier", "Change difficulty to Hard"
    if not is_explicit_create and (
        re.search(r"\b(?:make|change|set|switch|increase|decrease|more|less)\b.*\b(?:difficult|hard|harder|easy|easier|medium|challenging|advanced)\b", c_low) or
        re.search(r"\bmake\s+it\s+(?:harder|easier|hard|easy|medium|challenging)\b", c_low) or
        re.search(r"\b(?:higher|lower)\s+difficulty\b", c_low)
    ):
        target_diff = cur_diff
        if re.search(r"\b(hard|harder|difficult|more difficult|advanced|challenging|higher)\b", c_low):
            target_diff = "Hard"
        elif re.search(r"\b(easy|easier|simple|lower|beginner)\b", c_low):
            target_diff = "Easy"
        elif re.search(r"\b(medium|moderate|intermediate)\b", c_low):
            target_diff = "Medium"

        return ParsedIntent(
            intent=IntentType.CHANGE_DIFFICULTY,
            difficulty=target_diff,
            raw_message=cleaned,
        )

    # 4. CHANGE_TYPES Intent (only if not an explicit create command)
    # e.g., "Convert the next set into True/False questions", "Give me only MCQs", "Change to Short Answer"
    if not is_explicit_create and (
        re.search(r"\b(?:convert|change|switch|turn\s+into)\b.*\b(?:mcq|mcqs|multiple[\s-]*choice|true[\s/]*false|t/f|short[\s-]*answer|short)\b", c_low) or
        re.search(r"\b(?:only\s+mcqs?|only\s+true[\s/]*false|only\s+short[\s-]*answer)\b", c_low)
    ):
        new_types = []
        if re.search(r"\b(mcq|mcqs|multiple[\s-]*choice)\b", c_low):
            new_types.append("MCQ")
        if re.search(r"\b(true[\s/]*false|t/f|boolean)\b", c_low):
            new_types.append("True/False")
        if re.search(r"\b(short[\s-]*answer|short)\b", c_low):
            new_types.append("Short Answer")

        if not new_types:
            new_types = ["MCQ"]

        return ParsedIntent(
            intent=IntentType.CHANGE_TYPES,
            question_types=new_types,
            raw_message=cleaned,
        )

    # 5. DOCUMENT_QA Intent (evaluated before FOCUS_TOPIC to prevent document questions from being treated as topic focus)
    # e.g., "What does this paper say about...", "What is scaled dot-product?", "Summarize the key points", "What is covered in Chapter 2?"
    if has_doc and (
        c_low.startswith(("what is", "what does", "what are", "how does", "how do", "why does", "why is", "explain how", "summarize", "tell me about", "does the", "can you explain", "is there")) or
        re.search(r"\b(?:what\s+does\s+the\s+document|what\s+does\s+the\s+pdf|according\s+to\s+the\s+text)\b", c_low) or
        (c_low.endswith("?") and re.search(r"\b(?:document|paper|pdf|text|section|chapter|author|model)\b", c_low))
    ):
        return ParsedIntent(
            intent=IntentType.DOCUMENT_QA,
            raw_message=cleaned,
        )

    # 6. FOCUS_TOPIC Intent (only if not an explicit create command and not a question query)
    # e.g., "Cover only Chapter 2", "Cover Chapter 3", "Focus on Attention", "Restrict questions to Section 2"
    is_question_query = c_low.endswith("?") or c_low.startswith(("what", "how", "why", "does", "is", "are", "can", "tell me"))
    m_focus = re.search(
        r"\b(?:focus|cover|concentrate|limit|restrict)(?:\s+questions?|\s+the\s+quiz)?(?:\s+only|\s+specifically)?\s*(?:on|to)?\s+([a-zA-Z0-9\s,-]+?)(?:\.|$)",
        c_low,
    )
    if not is_explicit_create and not is_question_query and m_focus:
        topic_target = m_focus.group(1).strip()
        topic_target = re.sub(r"\b(the|this|that|from this pdf|in this document)\b", "", topic_target).strip()
        if len(topic_target) >= 2:
            return ParsedIntent(
                intent=IntentType.FOCUS_TOPIC,
                topic=topic_target.title(),
                raw_message=cleaned,
            )

    # 7. CREATE_QUIZ Intent
    # e.g., "Create 10 MCQs from this PDF", "Generate a 5 question quiz on Transformers", "Make 3 hard questions on Attention"
    if re.search(r"\b(?:create|generate|make|build|give\s+me)\b.*\b(?:quiz|questions?|mcqs?|assessment)\b", c_low) or not has_quiz or is_explicit_create:
        count = None
        m_cnt = re.search(r"\b(?:create|generate|make|build|give\s+me)\s+(\d{1,2})\b", c_low)
        if not m_cnt:
            m_cnt = re.search(r"\b(?:create|generate|make|build|give\s+me)\s+(?:[a-zA-Z/-]+\s+)*(\d{1,2})\b", c_low)
        if not m_cnt:
            m_cnt = re.search(r"\b(\d{1,2})\s*(?:[a-zA-Z/-]+\s+)*(?:questions?|items?|queries|mcqs?)\b", c_low)
        if m_cnt:
            count = int(m_cnt.group(1))
        elif not has_quiz:
            count = cur_count

        diff = cur_diff
        if "hard" in c_low or "difficult" in c_low or "advanced" in c_low:
            diff = "Hard"
        elif "easy" in c_low or "simple" in c_low or "beginner" in c_low:
            diff = "Easy"
        elif "medium" in c_low:
            diff = "Medium"

        qtypes = []
        if re.search(r"\b(mcqs?|multiple[\s-]*choice)\b", c_low):
            qtypes.append("MCQ")
        if re.search(r"\b(true[\s/]*false|t/f)\b", c_low):
            qtypes.append("True/False")
        if re.search(r"\b(short[\s-]*answer|short)\b", c_low):
            qtypes.append("Short Answer")
        if not qtypes:
            qtypes = list(cur_types)

        topic = cur_topic
        m_top = re.search(r"(?:about|on|regarding|covering|topic of)\s+([a-zA-Z0-9\s,-]+?)(?:\.|\n|include|using|with|and|,|from|$)", cleaned, re.IGNORECASE)
        if m_top:
            extracted_top = m_top.group(1).strip()
            extracted_top = re.sub(r"\b(from this pdf|from pdf|in this pdf|this document)\b", "", extracted_top, flags=re.IGNORECASE).strip()
            if len(extracted_top) >= 2:
                topic = extracted_top

        return ParsedIntent(
            intent=IntentType.CREATE_QUIZ,
            count=count,
            difficulty=diff,
            question_types=qtypes,
            topic=topic,
            raw_message=cleaned,
        )

    # 8. AMBIGUOUS / Clarification needed
    # If the user says "more", "help", "hello", "ok", or something ambiguous
    return ParsedIntent(
        intent=IntentType.AMBIGUOUS,
        raw_message=cleaned,
        clarification_msg=(
            "I'm here to help you customize your quiz! You can ask me to:\n"
            "- **Create questions:** *'Generate 10 MCQs on Transformers'*\n"
            "- **Change difficulty:** *'Make the questions harder'* or *'Make it easier'*\n"
            "- **Add questions:** *'Generate 5 additional questions'*\n"
            "- **Change question type:** *'Convert to True/False questions'*\n"
            "- **Focus on section:** *'Focus only on Attention Mechanism'*\n"
            "- **Explain an answer:** *'Explain Question 2'*"
        ),
    )


def format_explanation_response(
    quiz: Optional[GeneratedQuiz],
    q_num: int,
) -> str:
    """Formats an educational explanation for a question without regenerating the quiz."""
    if not quiz or not quiz.questions:
        return "⚠️ No active quiz found to explain. Please generate a quiz first!"

    if q_num < 1 or q_num > len(quiz.questions):
        return f"⚠️ Question {q_num} does not exist in the current quiz (available: Questions 1 to {len(quiz.questions)})."

    q = quiz.questions[q_num - 1]

    source_tag = format_question_source_label(q.source_page, q.source_section)
    source_info = f"📍 **Source Attribution:** `{source_tag}`\n\n" if source_tag else ""

    opts_str = ""
    if q.options:
        opts_str = "\n".join(f"- **({k})** {v}" for k, v in q.options.items()) + "\n\n"

    explanation_body = (
        f"### 💡 Explanation for Question {q_num}\n\n"
        f"**Question:**\n> {q.question}\n\n"
        f"{opts_str}"
        f"**Correct Answer:** `{q.correct_answer}`\n\n"
        f"**Document Explanation:**\n{q.explanation}\n\n"
        f"{source_info}"
        f"*Target Difficulty: {q.difficulty} &nbsp;|&nbsp; Question Type: {q.question_type}*"
    )
    return explanation_body


def handle_conversational_turn(
    user_message: str,
    conv_state: Dict[str, Any],
    generator: QuizGenerator,
    pdf_data: Optional[Dict[str, Any]],
    current_quiz: Optional[GeneratedQuiz],
    progress_callback: Optional[Any] = None,
    force_demo: bool = False,
) -> Tuple[str, Optional[GeneratedQuiz]]:
    """
    Executes a single conversational interaction turn.
    Updates conversation memory, routes intent safely, and returns (assistant_message, updated_quiz).
    """
    # Defensively ensure all required conversation state keys and defaults exist
    conv_state = ensure_conversation_state(conv_state)

    has_quiz = current_quiz is not None and len(current_quiz.questions) > 0
    has_doc = pdf_data is not None and pdf_data.get("is_valid") is True

    parsed = classify_intent(
        user_message=user_message,
        current_config=conv_state,
        has_quiz=has_quiz,
        has_doc=has_doc,
        current_quiz=current_quiz,
    )

    conv_state["last_intent"] = parsed.intent.value

    # Append user message to history
    conv_state["messages"].append({"role": "user", "content": user_message})

    def _respond(msg_text: str, quiz_res: Optional[GeneratedQuiz]) -> Tuple[str, Optional[GeneratedQuiz]]:
        conv_state["messages"].append({"role": "assistant", "content": msg_text})
        bound_conversation_history(conv_state)
        return msg_text, quiz_res

    # Intent 1: AMBIGUOUS
    if parsed.intent == IntentType.AMBIGUOUS:
        msg = parsed.clarification_msg or "Could you clarify what you would like to do with the quiz?"
        return _respond(msg, current_quiz)

    # Intent 2: EXPLAIN_ANSWER
    if parsed.intent == IntentType.EXPLAIN_ANSWER:
        q_target = parsed.target_question_num or 1
        msg = format_explanation_response(current_quiz, q_target)
        return _respond(msg, current_quiz)

    # Intent 3: DOCUMENT_QA
    if parsed.intent == IntentType.DOCUMENT_QA:
        if not has_doc:
            msg = "⚠️ Please upload a valid text-based PDF first to ask questions about its content."
            return _respond(msg, current_quiz)

        # Retrieve relevant passages for conceptual Q&A
        prioritized = prioritize_topic_passages(pdf_data, user_message, max_chars=3000)
        passages = prioritized.get("passages", [])
        if passages:
            top_snippet = passages[0]["text"]
            sec_name = passages[0].get("section", "Document")
            page_val = passages[0].get("page")
            p_label = f"Page {page_val} · " if page_val else ""
            msg = (
                f"### 📖 Grounded Document Excerpt ({p_label}{sec_name})\n\n"
                f"> {top_snippet}\n\n"
                f"Would you like me to formulate assessment questions on this topic?"
            )
        else:
            msg = f"The uploaded document does not appear to contain relevant context for '{user_message}'."

        return _respond(msg, current_quiz)

    # For generation intents, verify document or demo mode
    if not has_doc and not force_demo:
        msg = "⚠️ Please upload a valid text-based PDF document on the left before generating or modifying questions."
        return _respond(msg, current_quiz)

    # Intent: EDIT_QUESTIONS
    if parsed.intent == IntentType.EDIT_QUESTIONS:
        if not current_quiz or not current_quiz.questions:
            msg = "⚠️ There is no active quiz to edit. Please generate a quiz first!"
            return _respond(msg, current_quiz)

        targets = parsed.target_question_nums or ([parsed.target_question_num] if parsed.target_question_num else [1])
        valid_targets = []
        for t in targets:
            if 1 <= t <= len(current_quiz.questions):
                valid_targets.append(t)
            else:
                msg = f"⚠️ Question {t} does not exist in the current quiz (available: Questions 1 to {len(current_quiz.questions)})."
                return _respond(msg, current_quiz)

        # Build replacement questions only for valid_targets
        updated_questions = list(current_quiz.questions)
        replaced_info = []

        for t_num in valid_targets:
            t_idx = t_num - 1
            orig_q = updated_questions[t_idx]

            # Source context
            ctx_text = None
            src_p = orig_q.source_page
            src_s = orig_q.source_section

            if orig_q.source_passage_id and pdf_data:
                matched = next((p for p in pdf_data.get("passages", []) if p.get("id") == orig_q.source_passage_id), None)
                if matched:
                    ctx_text = matched.get("text")
                    src_p = matched.get("page", src_p)
                    src_s = matched.get("section", src_s)

            if not ctx_text and orig_q.source_page is not None and pdf_data:
                matched = next((p for p in pdf_data.get("passages", []) if p.get("page") == orig_q.source_page), None)
                if matched:
                    ctx_text = matched.get("text")
                    src_s = matched.get("section", src_s)

            if not ctx_text and pdf_data:
                prio = prioritize_topic_passages(pdf_data, f"{orig_q.topic} {orig_q.question}", max_chars=3000)
                if prio.get("passages"):
                    ctx_text = prio["passages"][0].get("text")
                    src_p = src_p if src_p is not None else prio["passages"][0].get("page", 1)
                    src_s = src_s if src_s is not None else prio["passages"][0].get("section", "Document")

            if not ctx_text and pdf_data:
                ctx_text = pdf_data.get("preview", "")[:3000]

            if not ctx_text:
                ctx_text = "Assessment context."

            target_diff = parsed.difficulty or orig_q.difficulty or "Medium"
            target_type = parsed.new_question_type or orig_q.question_type or "MCQ"

            # Avoid duplicates
            avoid_list = [q.question for q in updated_questions if q.question != orig_q.question]

            # Generate replacement question
            if force_demo or getattr(generator.llm_service, "provider", "") == "demo":
                if target_type == "True/False":
                    stem_val = f"In {orig_q.topic}, the documented architecture provides atomic document-level operations and flexible document schemas."
                    opts_val = None
                    ans_val = "True"
                    expl_val = f"The documented architecture confirms atomic document-level operations and schema flexibility in {orig_q.topic}."
                elif target_type == "Short Answer":
                    stem_val = f"In the context of {orig_q.topic}, what core architectural capability is documented?"
                    opts_val = None
                    ans_val = "Atomic document-level operations and flexible document schemas."
                    expl_val = f"The documented architecture supports atomic document-level operations and schema flexibility in {orig_q.topic}."
                else:
                    stem_val = f"In {orig_q.topic}, which principle is documented as standard architecture?"
                    opts_val = {
                        "A": "Atomic document-level updates with schema flexibility",
                        "B": "Strict rigid column storage with fixed byte offsets",
                        "C": "Random hash partitioning across all master nodes",
                        "D": "Mandatory synchronous locking across replicas"
                    }
                    ans_val = "A"
                    expl_val = "The documented architecture provides atomic document-level operations and flexible document schemas."

                rep_q = GeneratedQuestion(
                    question_id=orig_q.question_id,
                    question=stem_val,
                    question_type=target_type,
                    options=opts_val,
                    correct_answer=ans_val,
                    explanation=expl_val,
                    topic=orig_q.topic,
                    difficulty=target_diff,
                    source_page=src_p or 1,
                    source_section=src_s or "Architecture",
                    source_passage_id=orig_q.source_passage_id,
                    evidence="Document confirms atomic document-level operations.",
                    verification_status="verified",
                    slot_index=getattr(orig_q, "slot_index", None) or t_num,
                    expected_type=target_type,
                )
            else:
                import local_model_service
                import answer_verifier
                adapter_status = local_model_service.get_adapter_status()
                model, tokenizer = local_model_service.load_cached_peft_model(adapter_path=adapter_status["adapter_path"])
                diff_l = target_diff.lower()
                bloom = "Remember" if diff_l == "easy" else ("Analyze" if diff_l == "hard" else "Understand")
                if "scenario" in user_message.lower():
                    bloom = "Apply"

                q_dict, err = local_model_service.generate_single_question_local(
                    context=ctx_text,
                    topic=orig_q.topic or "General",
                    qtype=target_type,
                    difficulty=target_diff,
                    bloom_level=bloom,
                    model=model,
                    tokenizer=tokenizer,
                    avoid_questions=avoid_list,
                    pedagogical_instructions=f"User instruction: {user_message}. Generate fresh grounded question.",
                )

                if not q_dict:
                    q_dict, err = local_model_service.generate_single_question_local(
                        context=ctx_text,
                        topic=orig_q.topic or "General",
                        qtype=target_type,
                        difficulty=target_diff,
                        bloom_level=bloom,
                        model=model,
                        tokenizer=tokenizer,
                        avoid_questions=avoid_list,
                        pedagogical_instructions="Output valid JSON question.",
                        correction=f"Previous attempt error: {err}",
                    )

                if q_dict:
                    v_res = answer_verifier.verify_against_source(q_dict, ctx_text)
                    rep_q = GeneratedQuestion(
                        question_id=orig_q.question_id,
                        question=str(q_dict.get("question", "")).strip(),
                        question_type=target_type,
                        options=q_dict.get("options") if target_type == "MCQ" else None,
                        correct_answer=str(q_dict.get("correct_answer", "")).strip(),
                        explanation=str(q_dict.get("explanation", "")).strip() or orig_q.explanation,
                        topic=orig_q.topic,
                        difficulty=target_diff,
                        source_page=src_p,
                        source_section=src_s,
                        source_passage_id=orig_q.source_passage_id,
                        evidence=v_res.get("evidence"),
                        verification_status=v_res.get("status"),
                        verification_notes=v_res.get("reasons", []),
                        slot_index=getattr(orig_q, "slot_index", None) or t_num,
                        expected_type=target_type,
                    )
                else:
                    msg = f"❌ Could not generate replacement for Question {t_num}: {err}"
                    return _respond(msg, current_quiz)

            updated_questions[t_idx] = rep_q
            replaced_info.append(f"- **Question {t_num}** replaced (Type: `{target_type}`, Difficulty: `{target_diff}`)")

        # Create updated GeneratedQuiz
        new_quiz = GeneratedQuiz(
            title=current_quiz.title,
            topic=current_quiz.topic,
            difficulty=current_quiz.difficulty,
            questions=updated_questions,
            source_grounding=current_quiz.source_grounding,
            dataset_example_ids=current_quiz.dataset_example_ids,
            is_demo_mode=current_quiz.is_demo_mode,
            generation_note=f"In-place edited {len(valid_targets)} question(s).",
            topic_warning=current_quiz.topic_warning,
            validation_notes=current_quiz.validation_notes,
            selected_sections=current_quiz.selected_sections,
            topic_coverage=current_quiz.topic_coverage,
            missing_topics=current_quiz.missing_topics,
            assessment_spec=getattr(current_quiz, "assessment_spec", None),
            slot_allocations=getattr(current_quiz, "slot_allocations", None),
            missing_slots=getattr(current_quiz, "missing_slots", None),
            type_allocation={q.question_type: sum(1 for x in updated_questions if x.question_type == q.question_type) for q in updated_questions if q.question_type},
        )

        unchanged_count = len(updated_questions) - len(valid_targets)
        target_str = ", ".join(f"#{t}" for t in valid_targets)
        msg = (
            f"⚡ **In-Place Question Editing Completed!**\n\n"
            f"Replaced question(s) {target_str} while preserving the other {unchanged_count} question(s) exactly:\n"
            + "\n".join(replaced_info)
            + f"\n\n*Zero full-quiz regeneration was triggered.* The updated questions are ready in your quiz viewer below."
        )
        return _respond(msg, new_quiz)

    # Intent 4: ADD_QUESTIONS
    if parsed.intent == IntentType.ADD_QUESTIONS:
        if not current_quiz:
            # If no quiz exists yet, treat as create quiz
            parsed.intent = IntentType.CREATE_QUIZ
        else:
            current_total = len(current_quiz.questions)
            requested_add = parsed.count or 5

            # Enforce 50-question maximum limit
            if current_total >= MAX_SUPPORTED_QUESTIONS:
                msg = f"⚠️ The quiz already contains {current_total} questions, which is the maximum supported limit ({MAX_SUPPORTED_QUESTIONS})."
                return _respond(msg, current_quiz)

            actual_add = min(requested_add, MAX_SUPPORTED_QUESTIONS - current_total)
            target_topic = conv_state.get("current_topic", current_quiz.topic)
            target_diff = conv_state.get("current_difficulty", current_quiz.difficulty)
            target_types = parsed.question_types or conv_state.get("current_types", ["MCQ"])

            prompt_str = (
                f"Generate {actual_add} {target_diff} questions on {target_topic}. "
                f"Question types: {', '.join(target_types)}."
            )

            try:
                new_quiz = generator.generate_quiz(
                    pdf_text_or_dict=pdf_data,
                    user_prompt=prompt_str,
                    force_demo=force_demo,
                    progress_callback=progress_callback,
                )

                # Filter duplicates against existing questions
                existing_texts = [q.question for q in current_quiz.questions]
                deduped_new = []
                for nq in new_quiz.questions:
                    if not any(are_questions_duplicate(nq.question, eq) for eq in existing_texts):
                        deduped_new.append(nq)

                if not deduped_new:
                    # If all were duplicate, keep newly generated items to avoid empty addition
                    deduped_new = new_quiz.questions

                # Renumber questions contiguously
                start_q_num = current_total + 1
                for idx, q in enumerate(deduped_new, start=start_q_num):
                    q.question_id = f"Q{idx}"

                merged_questions = current_quiz.questions + deduped_new
                merged_sections = list(dict.fromkeys(
                    current_quiz.selected_sections + getattr(new_quiz, "selected_sections", [])
                ))

                updated_quiz = GeneratedQuiz(
                    title=current_quiz.title,
                    topic=current_quiz.topic,
                    difficulty=current_quiz.difficulty,
                    questions=merged_questions,
                    source_grounding=current_quiz.source_grounding,
                    dataset_example_ids=current_quiz.dataset_example_ids,
                    is_demo_mode=current_quiz.is_demo_mode,
                    generation_note=f"Expanded: Added {len(deduped_new)} question(s) ({len(merged_questions)} total).",
                    topic_warning=new_quiz.topic_warning or current_quiz.topic_warning,
                    validation_notes=current_quiz.validation_notes + new_quiz.validation_notes,
                    selected_sections=merged_sections,
                    topic_coverage=new_quiz.topic_coverage or current_quiz.topic_coverage,
                    missing_topics=new_quiz.missing_topics or current_quiz.missing_topics,
                )

                conv_state["target_count"] = len(merged_questions)
                msg = (
                    f"✅ **Added {len(deduped_new)} new question(s)** to your quiz!\n\n"
                    f"- Total Questions: **{len(merged_questions)} of {MAX_SUPPORTED_QUESTIONS} max**\n"
                    f"- Difficulty: `{target_diff}`\n"
                    f"- Added Types: `{', '.join(target_types)}`\n\n"
                    "Your updated quiz is ready in the player below."
                )
                return _respond(msg, updated_quiz)

            except Exception as exc:
                msg = f"❌ Failed to generate additional questions: {str(exc)}"
                return _respond(msg, current_quiz)

    # Intent 5: CHANGE_DIFFICULTY
    if parsed.intent == IntentType.CHANGE_DIFFICULTY:
        new_diff = parsed.difficulty or "Medium"
        conv_state["current_difficulty"] = new_diff
        active_count = len(current_quiz.questions) if (current_quiz and len(current_quiz.questions) > 0) else conv_state.get("target_count", 5)
        target_count = max(1, min(MAX_SUPPORTED_QUESTIONS, active_count))
        conv_state["target_count"] = target_count
        target_topic = conv_state.get("current_topic", "General PDF Content")
        target_types = conv_state.get("current_types", ["MCQ", "True/False", "Short Answer"])

        prompt_str = (
            f"Generate {target_count} {new_diff} questions on {target_topic}. "
            f"Types: {', '.join(target_types)}."
        )

        try:
            new_quiz = generator.generate_quiz(
                pdf_text_or_dict=pdf_data,
                user_prompt=prompt_str,
                force_demo=force_demo,
                progress_callback=progress_callback,
            )
            msg = (
                f"⚡ **Difficulty updated to `{new_diff}`!**\n\n"
                f"Regenerated **{len(new_quiz.questions)}** questions calibrated for **{new_diff}** cognitive depth. "
                "You can attempt the new questions below."
            )
            return _respond(msg, new_quiz)
        except Exception as exc:
            msg = f"❌ Could not update difficulty: {str(exc)}"
            return _respond(msg, current_quiz)

    # Intent 6: CHANGE_TYPES
    if parsed.intent == IntentType.CHANGE_TYPES:
        new_types = parsed.question_types or ["MCQ"]
        conv_state["current_types"] = new_types
        active_count = len(current_quiz.questions) if (current_quiz and len(current_quiz.questions) > 0) else conv_state.get("target_count", 5)
        target_count = max(1, min(MAX_SUPPORTED_QUESTIONS, active_count))
        conv_state["target_count"] = target_count
        target_topic = conv_state.get("current_topic", "General PDF Content")
        target_diff = conv_state.get("current_difficulty", "Medium")

        prompt_str = (
            f"Generate {target_count} {target_diff} questions on {target_topic}. "
            f"Format strictly as: {', '.join(new_types)}."
        )

        try:
            new_quiz = generator.generate_quiz(
                pdf_text_or_dict=pdf_data,
                user_prompt=prompt_str,
                force_demo=force_demo,
                progress_callback=progress_callback,
            )
            msg = (
                f"🔄 **Question types updated to `{', '.join(new_types)}`!**\n\n"
                f"Regenerated **{len(new_quiz.questions)}** questions matching your requested format. "
                "Available in the player below."
            )
            return _respond(msg, new_quiz)
        except Exception as exc:
            msg = f"❌ Could not change question types: {str(exc)}"
            return _respond(msg, current_quiz)

    # Intent 7: FOCUS_TOPIC
    if parsed.intent == IntentType.FOCUS_TOPIC:
        new_topic = parsed.topic or "General PDF Content"
        conv_state["current_topic"] = new_topic
        active_count = len(current_quiz.questions) if (current_quiz and len(current_quiz.questions) > 0) else conv_state.get("target_count", 5)
        target_count = max(1, min(MAX_SUPPORTED_QUESTIONS, active_count))
        conv_state["target_count"] = target_count
        target_diff = conv_state.get("current_difficulty", "Medium")
        target_types = conv_state.get("current_types", ["MCQ", "True/False", "Short Answer"])

        prompt_str = (
            f"Generate {target_count} {target_diff} questions focused strictly on {new_topic}. "
            f"Types: {', '.join(target_types)}."
        )

        try:
            new_quiz = generator.generate_quiz(
                pdf_text_or_dict=pdf_data,
                user_prompt=prompt_str,
                force_demo=force_demo,
                progress_callback=progress_callback,
            )
            sec_note = f" (Sourced from sections: {', '.join(new_quiz.selected_sections[:3])})" if new_quiz.selected_sections else ""
            msg = (
                f"🎯 **Topic focus updated to `{new_topic}`!**\n\n"
                f"Formulated **{len(new_quiz.questions)}** grounded questions targeting this topic{sec_note}. "
                "Explore them in the quiz player below."
            )
            return _respond(msg, new_quiz)
        except TopicMismatchError as tme:
            msg = (
                f"⚠️ **Topic Mismatch:** {tme.warning}\n\n"
                f"The topic '{tme.topic}' was not found in the uploaded document. "
                "Please specify a topic covered in the file, or upload a matching document."
            )
            return _respond(msg, current_quiz)
        except Exception as exc:
            msg = f"❌ Could not focus topic: {str(exc)}"
            return _respond(msg, current_quiz)

    # Intent 8: CREATE_QUIZ (Default / Full Generation)
    active_count = len(current_quiz.questions) if (current_quiz and len(current_quiz.questions) > 0) else conv_state.get("target_count", 5)
    target_count = parsed.count or active_count
    target_count = max(1, min(MAX_SUPPORTED_QUESTIONS, target_count))
    target_topic = parsed.topic or conv_state.get("current_topic", "General PDF Content")
    target_diff = parsed.difficulty or conv_state.get("current_difficulty", "Medium")
    target_types = parsed.question_types or conv_state.get("current_types", ["MCQ", "True/False", "Short Answer"])

    # Update state
    conv_state["target_count"] = target_count
    conv_state["current_topic"] = target_topic
    conv_state["current_difficulty"] = target_diff
    conv_state["current_types"] = target_types

    prompt_str = (
        f"Generate {target_count} {target_diff} questions on {target_topic}. "
        f"Types: {', '.join(target_types)}."
    )

    try:
        new_quiz = generator.generate_quiz(
            pdf_text_or_dict=pdf_data,
            user_prompt=prompt_str,
            force_demo=force_demo,
            progress_callback=progress_callback,
        )
        msg = (
            f"🎉 **Created {len(new_quiz.questions)} questions on `{target_topic}`!**\n\n"
            f"- **Difficulty:** `{target_diff}`\n"
            f"- **Types:** `{', '.join(target_types)}`\n"
            f"- **Grounding:** {len(new_quiz.selected_sections)} section(s) selected via BM25 + MMR\n\n"
            "Your quiz has been loaded into the player below. You can answer the questions, "
            "or ask me to refine them (e.g., *'Make them harder'* or *'Add 5 more questions'*)."
        )
        return _respond(msg, new_quiz)
    except TopicMismatchError as tme:
        msg = (
            f"⚠️ **Topic Mismatch Detected:** {tme.warning}\n\n"
            f"The uploaded document does not contain mentions of '{tme.topic}'. "
            "Questions in PDF-grounded mode must be grounded in the text."
        )
        return _respond(msg, current_quiz)
    except Exception as exc:
        msg = f"❌ Generation encountered an error: {str(exc)}"
        return _respond(msg, current_quiz)
