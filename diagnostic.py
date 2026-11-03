"""
diagnostic.py - Diagnostic assessment and topic-wise knowledge analysis (pure logic, no Streamlit).

Pipeline:
1. extract_document_topics(): topics come ONLY from the document: section headings found by the
   existing passage segmenter, or (when a PDF has no detectable headings) honest page-based topics.
2. build_diagnostic_prompt() / run_diagnostic(): whole-document quiz via the existing QuizGenerator.
3. map_question_to_topic(): each question is mapped to one document topic with an explicit basis
   (section metadata > evidence quote > single-topic page > content match) or left "unmapped".
   Topics and scores are never invented.
4. analyze_diagnostic(): overall and topic-wise results from the existing QuizEvaluator output.
5. Session store helpers keep attempts per document fingerprint so different PDFs never mix.
"""

import hashlib
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from answer_verifier import content_tokens, evidence_in_source
from conversational_agent import compute_document_fingerprint
from pdf_processor import segment_document_into_passages

STRONG_THRESHOLD = 75.0     # accuracy (%) at or above which a topic is "Strong"
WEAK_THRESHOLD = 50.0       # accuracy (%) below which a topic is "Weak"
MIN_QUESTIONS_FOR_STATUS = 2  # fewer questions -> status is reported as tentative
CONTENT_MATCH_MIN = 0.35    # minimum token overlap for a content-based topic match
CONTENT_MATCH_MARGIN = 0.05  # best match must beat the runner-up by this much
CORRECT_SCORE = 0.8         # same threshold QuizEvaluator uses for "is_correct"

_GENERIC_SECTIONS = {"", "general", "general overview", "context", "none"}
UNMAPPED = "Unmapped"


# ---------------------------------------------------------------------------
# Document identity
# ---------------------------------------------------------------------------

def document_fingerprint(pdf_data: Optional[Dict[str, Any]], filename: Optional[str] = None) -> Optional[str]:
    """Existing conversational fingerprint, strengthened with a hash of the full extracted text."""
    base = compute_document_fingerprint(pdf_data, filename)
    if base is None:
        return None
    full = hashlib.sha256(str(pdf_data.get("text", "")).encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{base}_{full}"


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------

def _norm(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def clean_heading(heading: str) -> str:
    """'4. Positional Encoding' -> 'Positional Encoding' (display name only)."""
    return re.sub(r"^\s*(\d+(\.\d+)*\.?|[A-Z]\.)\s+", "", str(heading or "")).strip() or str(heading or "").strip()


def extract_document_topics(pdf_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Topics from the document's own section headings (via segment_document_into_passages).
    Falls back to one topic per page when no headings are detected, labelled basis="page".
    Returns [] for a missing or invalid document.
    """
    if not pdf_data or not pdf_data.get("is_valid") or not pdf_data.get("page_texts"):
        return []
    passages = segment_document_into_passages(
        pdf_data["page_texts"], has_page_numbers=pdf_data.get("has_page_numbers")
    )
    topics: Dict[str, Dict[str, Any]] = {}
    for p in passages:
        heading = (p.get("section") or p.get("section_heading") or "").strip()
        if _norm(heading) in _GENERIC_SECTIONS:
            continue
        key = _norm(clean_heading(heading))
        t = topics.setdefault(key, {"name": clean_heading(heading), "heading": heading, "pages": [],
                                    "text": "", "passage_count": 0, "basis": "heading", "passages": []})
        if p.get("page") is not None and p["page"] not in t["pages"]:
            t["pages"].append(p["page"])
        t["text"] += " " + p.get("text", "")
        t["passage_count"] += 1
        t["passages"].append({"page": p.get("page"), "text": p.get("text", "")})

    if not topics:  # no headings: honest page-based topics
        for p in passages:
            if p.get("page") is None:
                continue
            key = f"page {p['page']}"
            t = topics.setdefault(key, {"name": f"Page {p['page']}", "heading": None, "pages": [p["page"]],
                                        "text": "", "passage_count": 0, "basis": "page", "passages": []})
            t["text"] += " " + p.get("text", "")
            t["passage_count"] += 1
            t["passages"].append({"page": p.get("page"), "text": p.get("text", "")})

    result = []
    for i, t in enumerate(topics.values(), 1):
        t["topic_id"] = f"T{i}"
        t["text"] = t["text"].strip()
        result.append(t)
    return result


def map_question_to_topic(question: Any, topics: List[Dict[str, Any]]) -> Tuple[Optional[str], str]:
    """
    Map one question (GeneratedQuestion or dict) to a topic id.
    Returns (topic_id, basis) where basis is one of: "section metadata", "evidence quote",
    "page metadata", "content match", or (None, "unmapped").
    """
    get = (lambda k: question.get(k)) if isinstance(question, dict) else (lambda k: getattr(question, k, None))
    if not topics:
        return None, "unmapped"

    # 1. Verified section provenance
    sec = _norm(clean_heading(get("source_section") or ""))
    if sec and sec not in _GENERIC_SECTIONS:
        for t in topics:
            names = {_norm(t["name"]), _norm(clean_heading(t.get("heading") or ""))} - {""}
            if sec in names:
                return t["topic_id"], "section metadata"
        for t in topics:
            name = _norm(t["name"])
            if name and (name in sec or sec in name):
                return t["topic_id"], "section metadata"

    # 2. Evidence quote located in exactly one topic
    evidence = get("evidence")
    if evidence:
        hits = [t for t in topics if evidence_in_source(evidence, t["text"])]
        if len(hits) == 1:
            return hits[0]["topic_id"], "evidence quote"

    # 3. Page provenance, only when that page holds a single topic
    page = get("source_page")
    if page is not None:
        on_page = [t for t in topics if page in t.get("pages", [])]
        if len(on_page) == 1:
            return on_page[0]["topic_id"], "page metadata"

    # 4. Content match on question + keyed answer + explanation
    options = get("options") or {}
    key = get("correct_answer")
    answer_text = options.get(key, key) if isinstance(options, dict) else key
    q_tokens = content_tokens(" ".join(str(x or "") for x in (get("question"), answer_text, get("explanation"))))
    if q_tokens:
        scored = []
        for t in topics:
            ref = set(content_tokens(t["text"] + " " + t["name"]))
            scored.append((sum(tok in ref for tok in q_tokens) / len(q_tokens), t["topic_id"]))
        scored.sort(reverse=True)
        best = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if best[0] >= CONTENT_MATCH_MIN and best[0] - runner_up >= CONTENT_MATCH_MARGIN:
            return best[1], "content match"
    return None, "unmapped"


# ---------------------------------------------------------------------------
# Diagnostic generation
# ---------------------------------------------------------------------------

def split_type_counts(n: int, types: List[str]) -> Dict[str, int]:
    """Spread n questions as evenly as possible over the selected types (in the given order)."""
    types = [t for t in types if t in ("MCQ", "True/False", "Short Answer")] or ["MCQ"]
    base, extra = divmod(n, len(types))
    return {t: base + (1 if i < extra else 0) for i, t in enumerate(types) if base + (1 if i < extra else 0) > 0}


def build_diagnostic_prompt(n: int, difficulty: str, types: List[str]) -> str:
    """
    Whole-document prompt for parse_user_prompt(). Deliberately contains no topic phrase
    ("about/on/covering ..."), so retrieval uses MMR across the entire document.
    """
    names = {"MCQ": "MCQ", "True/False": "True/False", "Short Answer": "short answer"}
    parts = [f"{c} {names[t]}" for t, c in split_type_counts(n, types).items()]
    listing = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"Generate {n} questions. Include {listing} questions. Use {difficulty.lower()} difficulty."


def run_diagnostic(generator: Any, pdf_data: Dict[str, Any], n: int, difficulty: str, types: List[str],
                   force_demo: bool = False, progress_callback: Optional[Any] = None) -> Any:
    """Generate a diagnostic quiz with the existing QuizGenerator pipeline."""
    return generator.generate_quiz(
        pdf_text_or_dict=pdf_data,
        user_prompt=build_diagnostic_prompt(n, difficulty, types),
        force_demo=force_demo,
        progress_callback=progress_callback,
    )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def source_label(page: Any, section: Any) -> Optional[str]:
    if page is not None and section and _norm(section) not in _GENERIC_SECTIONS:
        return f"Page {page} · {section}"
    if page is not None:
        return f"Page {page}"
    if section and _norm(section) not in _GENERIC_SECTIONS:
        return f"Section · {section}"
    return None


def _status(accuracy: float, n: int) -> str:
    level = "Strong" if accuracy >= STRONG_THRESHOLD else ("Developing" if accuracy >= WEAK_THRESHOLD else "Weak")
    return level if n >= MIN_QUESTIONS_FOR_STATUS else f"{level} (tentative)"


def analyze_diagnostic(quiz: Any, evaluation: Dict[str, Any], topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Combine QuizEvaluator output with document topics. Only topics that actually received
    questions get scores; untested topics are listed as "not assessed".
    """
    results = list((evaluation or {}).get("detailed_results", []))
    questions = {q.question_id: q for q in getattr(quiz, "questions", [])}
    by_id = {t["topic_id"]: t for t in topics}

    reviews = []
    stats: Dict[str, Dict[str, float]] = {}
    for r in results:
        q = questions.get(r.get("question_id"))
        topic_id, basis = map_question_to_topic(q if q is not None else r, topics)
        topic_name = by_id[topic_id]["name"] if topic_id else UNMAPPED
        score = float(r.get("score", 0.0))
        correct = score >= CORRECT_SCORE
        options = r.get("options") or {}
        key = r.get("correct_answer")
        reviews.append({
            "question_id": r.get("question_id"),
            "question": r.get("question"),
            "question_type": r.get("question_type"),
            "options": options or None,
            "user_answer": r.get("user_answer"),
            "correct_answer": key,
            "correct_answer_text": options.get(key) if isinstance(options, dict) and key in options else key,
            "score": score,
            "is_correct": correct,
            "feedback": r.get("feedback"),
            "explanation": r.get("explanation"),
            "evidence": r.get("evidence"),
            "verification_status": r.get("verification_status"),
            "source": source_label(r.get("source_page"), r.get("source_section")),
            "topic_id": topic_id,
            "topic": topic_name,
            "mapping_basis": basis,
        })
        s = stats.setdefault(topic_id or UNMAPPED, {"questions": 0, "earned": 0.0, "correct": 0})
        s["questions"] += 1
        s["earned"] += score
        s["correct"] += int(correct)

    topic_rows = []
    for tid, s in stats.items():
        if tid == UNMAPPED:
            continue
        acc = round(100.0 * s["earned"] / s["questions"], 1)
        t = by_id[tid]
        topic_rows.append({"topic_id": tid, "topic": t["name"], "pages": t.get("pages", []),
                           "questions": int(s["questions"]), "correct": int(s["correct"]),
                           "earned": round(s["earned"], 2), "accuracy": acc, "status": _status(acc, s["questions"])})
    topic_rows.sort(key=lambda row: (row["accuracy"], -row["questions"]))

    total = len(results)
    earned = sum(r["score"] for r in reviews)
    strong = [r["topic"] for r in topic_rows if r["status"].startswith("Strong")]
    weak = [r["topic"] for r in topic_rows if r["status"].startswith("Weak")]
    developing = [r["topic"] for r in topic_rows if r["status"].startswith("Developing")]
    tested = {r["topic_id"] for r in topic_rows}
    not_assessed = [t["name"] for t in topics if t["topic_id"] not in tested]
    incorrect = [r for r in reviews if not r["is_correct"]]

    revision = []
    for r in incorrect:
        revision.append({
            "topic": r["topic"],
            "concept": r["correct_answer_text"],
            "evidence": r["evidence"] or r["explanation"],
            "source": r["source"],
        })

    return {
        "overall": {
            "total_questions": total,
            "correct": sum(r["is_correct"] for r in reviews),
            "earned_points": round(earned, 2),
            "percentage": round(100.0 * earned / total, 1) if total else 0.0,
        },
        "topics": topic_rows,
        "strong_topics": strong,
        "developing_topics": developing,
        "weak_topics": weak,
        "not_assessed_topics": not_assessed,
        "unmapped_questions": stats.get(UNMAPPED, {}).get("questions", 0),
        "incorrect_questions": incorrect,
        "reviews": reviews,
        "revision_concepts": revision,
        "recommendation": recommend_next_action(topic_rows, not_assessed, total),
        "document_topic_count": len(topics),
    }


def recommend_next_action(topic_rows: List[Dict[str, Any]], not_assessed: List[str], total: int) -> Dict[str, Any]:
    """Rule-based next step from measured topic results only."""
    if total == 0:
        return {"action": "none", "topics": [], "message": "No answered questions to analyze yet."}

    def pages(row):
        p = row.get("pages") or []
        if not p:
            return ""
        return f" (page {p[0]})" if len(p) == 1 else f" (pages {', '.join(map(str, p))})"

    weak = [r for r in topic_rows if r["status"].startswith("Weak")]
    developing = [r for r in topic_rows if r["status"].startswith("Developing")]
    if weak:
        names = "; ".join(f"{r['topic']}{pages(r)}" for r in weak[:3])
        return {"action": "revise", "topics": [r["topic"] for r in weak[:3]],
                "message": f"Revise first: {names}. Then take a follow-up quiz on these topics."}
    if developing:
        names = "; ".join(f"{r['topic']}{pages(r)}" for r in developing[:3])
        return {"action": "practice", "topics": [r["topic"] for r in developing[:3]],
                "message": f"Practise to consolidate: {names}."}
    if not_assessed:
        return {"action": "assess", "topics": not_assessed[:3],
                "message": "All assessed topics are strong. Assess the remaining topics: " + ", ".join(not_assessed[:3]) + "."}
    if not topic_rows:
        return {"action": "retake", "topics": [],
                "message": "Questions could not be linked to document topics; retake the diagnostic on a PDF with clear sections."}
    return {"action": "advance", "topics": [],
            "message": "All assessed topics are strong. Try the diagnostic at a harder difficulty."}


# ---------------------------------------------------------------------------
# Session store (per document fingerprint)
# ---------------------------------------------------------------------------

def get_document_store(store: Dict[str, Any], fingerprint: str, doc_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Return (creating if needed) the store entry for one document.
    Diagnostic attempts live in "attempts"/"active"; adaptive practice attempts are kept
    separately in "adaptive_attempts"/"adaptive_active".
    """
    entry = store.setdefault(fingerprint, {"doc_name": doc_name, "attempts": [], "active": None})
    entry.setdefault("adaptive_attempts", [])
    entry.setdefault("adaptive_active", None)
    if doc_name and not entry.get("doc_name"):
        entry["doc_name"] = doc_name
    return entry


def new_attempt(quiz: Any, topics: List[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    return {"attempt_id": uuid.uuid4().hex[:8], "created": datetime.now().isoformat(timespec="seconds"),
            "settings": dict(settings), "quiz": quiz, "topics": topics,
            "answers": {}, "evaluation": None, "analysis": None}


def complete_attempt(entry: Dict[str, Any], attempt: Dict[str, Any], answers: Dict[str, str],
                     evaluation: Dict[str, Any], kind: str = "diagnostic") -> Dict[str, Any]:
    """
    Score an active attempt, append it to the document's history and clear the active slot.
    kind="diagnostic" -> entry["attempts"]; kind="adaptive" -> entry["adaptive_attempts"].
    """
    attempt["answers"] = dict(answers)
    attempt["evaluation"] = evaluation
    attempt["analysis"] = analyze_diagnostic(attempt["quiz"], evaluation, attempt["topics"])
    attempt["completed"] = datetime.now().isoformat(timespec="seconds")
    attempt["kind"] = kind
    entry["seq"] = entry.get("seq", 0) + 1
    attempt["seq"] = entry["seq"]  # chronological order across diagnostic and adaptive attempts
    if kind == "adaptive":
        entry.setdefault("adaptive_attempts", []).append(attempt)
        entry["adaptive_active"] = None
    else:
        entry["attempts"].append(attempt)
        entry["active"] = None
    return attempt
