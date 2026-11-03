"""
adaptive.py - Adaptive learning on top of the Diagnostic Assessment (pure logic, no Streamlit).

Flow: diagnostic results -> practice-topic ranking -> topic-targeted quiz -> reassessment -> progress.

Design rules:
- Reuses the existing pipeline: questions come from QuizGenerator.generate_quiz() run on a
  sub-document made ONLY of the selected topics' own PDF passages (real pages and headings),
  and are scored by QuizEvaluator / diagnostic.analyze_diagnostic().
- Evidence is never invented: topic accuracy is only reported from submitted answers, and no
  difficulty or mastery decision is made from fewer than MIN_EVIDENCE questions.
- Duplicates of earlier questions on the same document are excluded via the generator's
  existing duplicate checks (exclude_questions) plus a final safety filter.
"""

from typing import Any, Dict, List, Optional, Tuple

from diagnostic import STRONG_THRESHOLD, WEAK_THRESHOLD, build_diagnostic_prompt

MIN_EVIDENCE = 2            # questions needed before a topic decision is made
CHARS_PER_QUESTION = 120    # rough source-text budget per distinct grounded question
MIN_TOPIC_CHARS = 80        # below this a section cannot support a grounded question
IMPROVED_PP = 20.0          # percentage-point gain counted as "Improved"
IMPROVING_PP = 5.0          # smaller gain counted as "Improving"


# ---------------------------------------------------------------------------
# Attempt history
# ---------------------------------------------------------------------------

def all_attempts(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Diagnostic + adaptive attempts for one document, oldest first."""
    attempts = [dict(a, kind=a.get("kind", "diagnostic")) for a in entry.get("attempts", [])]
    attempts += [dict(a, kind="adaptive") for a in entry.get("adaptive_attempts", [])]
    return sorted(attempts, key=lambda a: (a.get("seq", 0), a.get("completed") or ""))


def _topic_row(attempt: Dict[str, Any], topic_name: str) -> Optional[Dict[str, Any]]:
    for row in (attempt.get("analysis") or {}).get("topics", []):
        if row["topic"] == topic_name:
            return row
    return None


def topic_evidence(entry: Dict[str, Any], topic_name: str, min_n: int = MIN_EVIDENCE) -> Dict[str, Any]:
    """
    Most recent evidence for a topic: walk attempts newest-first and pool the topic's results
    until at least `min_n` questions are covered. Returns questions, earned, accuracy (or None),
    attempts_used, and sufficient (questions >= min_n).
    """
    n, earned, used = 0, 0.0, 0
    for attempt in reversed(all_attempts(entry)):
        row = _topic_row(attempt, topic_name)
        if row is None:
            continue
        n += row["questions"]
        earned += row["earned"]
        used += 1
        if n >= min_n:
            break
    return {"questions": n, "earned": round(earned, 2), "attempts_used": used,
            "accuracy": round(100.0 * earned / n, 1) if n else None, "sufficient": n >= min_n}


def _level(accuracy: Optional[float]) -> Optional[str]:
    if accuracy is None:
        return None
    return "Strong" if accuracy >= STRONG_THRESHOLD else ("Developing" if accuracy >= WEAK_THRESHOLD else "Weak")


# ---------------------------------------------------------------------------
# Practice-topic selection
# ---------------------------------------------------------------------------

def rank_practice_topics(entry: Dict[str, Any], topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    One row per document topic with its latest pooled evidence, ordered for practice:
    Weak first, then Developing, then Strong, then not assessed; lower accuracy first.
    """
    order = {"Weak": 0, "Developing": 1, "Strong": 2, None: 3}
    rows = []
    for t in topics:
        ev = topic_evidence(entry, t["name"])
        level = _level(ev["accuracy"])
        rows.append({
            "topic": t["name"], "topic_id": t["topic_id"], "pages": t.get("pages", []),
            "questions": ev["questions"], "accuracy": ev["accuracy"], "level": level,
            "status": ("Not assessed" if level is None else level + ("" if ev["sufficient"] else " (tentative)")),
            "sufficient": ev["sufficient"],
        })
    rows.sort(key=lambda r: (order[r["level"]], r["accuracy"] if r["accuracy"] is not None else 101.0, r["topic"]))
    return rows


def recommended_topics(ranked: List[Dict[str, Any]], limit: int = 1) -> List[str]:
    """Weak/Developing topics first (most in need of practice); never recommends Strong topics."""
    return [r["topic"] for r in ranked if r["level"] in ("Weak", "Developing")][:limit]


def recommend_difficulty(entry: Dict[str, Any], topic_names: List[str]) -> Tuple[str, str]:
    """
    Difficulty from pooled latest evidence across the selected topics:
    <50% -> Easy, 50-74% -> Medium, >=75% -> Hard. Fewer than MIN_EVIDENCE questions -> Medium (default).
    Returns (difficulty, rationale).
    """
    n, earned = 0, 0.0
    for name in topic_names:
        ev = topic_evidence(entry, name)
        n += ev["questions"]
        earned += ev["earned"]
    if n < MIN_EVIDENCE:
        return "Medium", (f"Only {n} answered question(s) on the selected topic(s), not enough to adapt "
                          "difficulty, so Medium is the default.")
    acc = 100.0 * earned / n
    if acc < WEAK_THRESHOLD:
        return "Easy", f"Recent accuracy {acc:.0f}% over {n} questions, so start with Easy questions."
    if acc < STRONG_THRESHOLD:
        return "Medium", f"Recent accuracy {acc:.0f}% over {n} questions, so Medium questions."
    return "Hard", f"Recent accuracy {acc:.0f}% over {n} questions, so Hard questions for deeper application."


# ---------------------------------------------------------------------------
# Targeted generation
# ---------------------------------------------------------------------------

def topic_capacity(topic: Dict[str, Any]) -> int:
    """Rough number of distinct questions a section's text can ground (0 if too short)."""
    chars = len(topic.get("text", ""))
    return 0 if chars < MIN_TOPIC_CHARS else max(1, chars // CHARS_PER_QUESTION)


def plan_adaptive_quiz(selected: List[Dict[str, Any]], requested: int) -> Dict[str, Any]:
    """
    Check that the selected sections can support the request. Returns
    {"count": n_to_generate, "usable": [topics], "skipped": [(name, reason)], "message": str|None}.
    """
    usable, skipped, capacity = [], [], 0
    for t in selected:
        cap = topic_capacity(t)
        if cap == 0:
            skipped.append((t["name"], f"the section has only {len(t.get('text', ''))} characters of text"))
        else:
            usable.append(t)
            capacity += cap
    if not usable:
        return {"count": 0, "usable": [], "skipped": skipped,
                "message": "The PDF does not contain enough text on the selected topic(s) to write grounded questions."}
    count = min(requested, capacity)
    message = None
    if count < requested:
        message = (f"The selected section(s) contain enough material for about {capacity} distinct question(s); "
                   f"generating {count} instead of {requested} to avoid repetitive or unsupported questions.")
    return {"count": count, "usable": usable, "skipped": skipped, "message": message}


def build_topic_document(topics: List[Dict[str, Any]], has_page_numbers: Optional[bool] = True) -> Dict[str, Any]:
    """
    Sub-document holding only the given topics' passages, keeping real page numbers and
    the section heading as each passage's first line (so the existing segmenter re-detects it).
    """
    page_texts = []
    for t in topics:
        for p in t.get("passages", []):
            text = f"{t['heading']}\n{p['text']}" if t.get("heading") else p["text"]
            page_texts.append({"page": p.get("page") if p.get("page") is not None else 1, "text": text})
    combined = "\n\n".join(pt["text"] for pt in page_texts)
    return {"is_valid": bool(combined.strip()), "text": combined, "page_texts": page_texts,
            "page_count": len({pt["page"] for pt in page_texts}), "final_char_count": len(combined),
            "original_char_count": len(combined), "preview": combined[:600], "truncated": False,
            "has_page_numbers": bool(has_page_numbers), "error_message": None}


def previous_question_texts(entry: Dict[str, Any]) -> List[str]:
    """Every question already asked on this document (diagnostic and adaptive)."""
    texts = []
    for a in all_attempts(entry) + [x for x in (entry.get("active"), entry.get("adaptive_active")) if x]:
        texts += [q.question for q in getattr(a.get("quiz"), "questions", [])]
    return texts


def run_adaptive_quiz(generator: Any, entry: Dict[str, Any], selected: List[Dict[str, Any]], count: int,
                      difficulty: str, types: List[str], has_page_numbers: Optional[bool] = True,
                      progress_callback: Optional[Any] = None) -> Any:
    """
    Generate a topic-targeted quiz with the existing QuizGenerator (live generation only),
    excluding questions asked before on this document. Raises ValueError if nothing new remains.
    """
    from local_model_service import are_questions_duplicate

    previous = previous_question_texts(entry)
    quiz = generator.generate_quiz(
        pdf_text_or_dict=build_topic_document(selected, has_page_numbers),
        user_prompt=build_diagnostic_prompt(count, difficulty, types),
        force_demo=False,
        progress_callback=progress_callback,
        exclude_questions=previous or None,
    )
    fresh = [q for q in quiz.questions if not any(are_questions_duplicate(q.question, p) for p in previous)]
    if not fresh:
        raise ValueError("Every generated question repeated an earlier one; try another topic or difficulty.")
    if len(fresh) < len(quiz.questions):
        quiz.validation_notes = list(quiz.validation_notes) + [
            f"Repeat filter: removed {len(quiz.questions) - len(fresh)} question(s) already asked in earlier attempts."]
        quiz.questions = fresh
    return quiz


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def progress_label(initial: Optional[float], latest: Optional[float], tentative: bool) -> str:
    if latest is None:
        return "Not assessed"
    if initial is None:
        label = "New: " + (_level(latest) or "")
    elif latest >= STRONG_THRESHOLD and initial >= STRONG_THRESHOLD:
        label = "Strong"
    elif latest - initial >= IMPROVED_PP:
        label = "Improved"
    elif latest - initial >= IMPROVING_PP:
        label = "Improving"
    elif latest - initial <= -IMPROVING_PP:
        label = "Declined"
    else:
        label = "No change"
    return label + (" (tentative)" if tentative else "")


def compute_progress(entry: Dict[str, Any], topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare each topic's first diagnostic result with its most recent result (any attempt type).
    All values come from submitted attempts; topics never assessed are reported as such.
    """
    history = all_attempts(entry)
    diagnostics = [a for a in history if a["kind"] == "diagnostic"]
    adaptives = [a for a in history if a["kind"] == "adaptive"]
    first_diag = diagnostics[0] if diagnostics else None

    rows = []
    for t in topics:
        init_row = _topic_row(first_diag, t["name"]) if first_diag else None
        latest_row, attempts_with_topic = None, 0
        for a in history:
            r = _topic_row(a, t["name"])
            if r is not None:
                latest_row = r
                attempts_with_topic += 1
        init_acc = init_row["accuracy"] if init_row else None
        latest_acc = latest_row["accuracy"] if latest_row else None
        tentative = any(r is not None and r["questions"] < MIN_EVIDENCE for r in (init_row, latest_row))
        rows.append({
            "topic": t["name"], "pages": t.get("pages", []),
            "diagnostic": init_acc, "latest": latest_acc,
            "change": round(latest_acc - init_acc, 1) if init_acc is not None and latest_acc is not None else None,
            "attempts": attempts_with_topic,
            "progress": progress_label(init_acc, latest_acc, tentative) if attempts_with_topic else "Not assessed",
        })

    ranked = rank_practice_topics(entry, topics)
    nxt = recommended_topics(ranked)
    if nxt:
        next_msg = f"Practise next: {nxt[0]}."
    elif any(r["level"] is None for r in ranked):
        nxt = [next(r["topic"] for r in ranked if r["level"] is None)]
        next_msg = f"All assessed topics are strong; assess next: {nxt[0]}."
    elif ranked:
        next_msg = "All topics are strong on current evidence; try a Hard diagnostic to confirm."
    else:
        next_msg = "No topics detected in this document."

    return {
        "initial_diagnostic_score": first_diag["analysis"]["overall"]["percentage"] if first_diag else None,
        "latest_adaptive_score": adaptives[-1]["analysis"]["overall"]["percentage"] if adaptives else None,
        "diagnostic_attempts": len(diagnostics),
        "adaptive_attempts": len(adaptives),
        "topics": rows,
        "improved": [r["topic"] for r in rows if r["progress"].startswith(("Improved", "Improving"))],
        "needs_attention": [r["topic"] for r in rows
                            if r["latest"] is not None and r["latest"] < STRONG_THRESHOLD],
        "next_topic": nxt[0] if nxt else None,
        "next_message": next_msg,
        "history": [{
            "#": i, "Type": a["kind"].capitalize(), "Completed": a.get("completed"),
            "Difficulty": a.get("settings", {}).get("difficulty"),
            "Topics": ", ".join(a.get("settings", {}).get("topics", [])) or "Whole document",
            "Questions": a["analysis"]["overall"]["total_questions"],
            "Score (%)": a["analysis"]["overall"]["percentage"],
        } for i, a in enumerate(history, 1)],
    }
