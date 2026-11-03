"""
diagnostic_ui.py - Streamlit view for the Diagnostic Assessment feature.

All state lives in st.session_state["diagnostic_store"], keyed by document fingerprint
(see diagnostic.get_document_store), so results from different PDFs are never mixed.
"""

import hashlib
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from answer_verifier import STATUS_LABELS
from diagnostic import (
    complete_attempt,
    document_fingerprint,
    extract_document_topics,
    get_document_store,
    new_attempt,
    run_diagnostic,
)
from pdf_processor import extract_text_from_pdf
from quiz_evaluator import QuizEvaluator
from quiz_generator import QuizGenerator
from ui_messages import ANSWER_KEY_NOTICE, show_generation_error

_STATUS_COLORS = {"Strong": "#16a34a", "Developing": "#d97706", "Weak": "#dc2626"}


def _current_document() -> tuple:
    """Return (pdf_data, filename) chosen for the diagnostic, or (None, None)."""
    main_doc = st.session_state.get("extracted_pdf_data")
    main_name = (st.session_state.get("conversation_state") or {}).get("current_doc_name")
    has_main = bool(main_doc and main_doc.get("is_valid"))

    choice = "upload"
    if has_main:
        choice = st.radio(
            "Document",
            ["main", "upload"],
            format_func=lambda c: f"Use the PDF from the Quiz Generator tab ({main_name or 'uploaded document'})"
            if c == "main" else "Upload a different PDF",
            horizontal=True,
            key="diag_doc_choice",
        )
    if choice == "main":
        return main_doc, main_name

    uploaded = st.file_uploader("Upload a text-based PDF for the diagnostic", type=["pdf"], key="diag_uploader")
    if uploaded is None:
        return None, None
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    cache = st.session_state.get("diag_pdf_cache") or {}
    if cache.get("digest") != digest:  # extract once per distinct upload, not on every rerun
        with st.spinner("Extracting text via PyMuPDF..."):
            cache = {"digest": digest, "name": uploaded.name, "data": extract_text_from_pdf(data)}
        st.session_state.diag_pdf_cache = cache
    if not cache["data"].get("is_valid"):
        st.error(f"⚠️ {cache['data'].get('error_message')}")
        return None, None
    return cache["data"], cache["name"]


def _render_answer_form(entry: Dict[str, Any], attempt: Dict[str, Any], llm_service: Any,
                        kind: str = "diagnostic") -> None:
    """Answer form shared by diagnostic and adaptive attempts (kind selects the storage slot)."""
    quiz = attempt["quiz"]
    aid = attempt["attempt_id"]
    s = attempt["settings"]
    title = "Answer the diagnostic" if kind == "diagnostic" else "Answer the practice quiz"
    st.markdown(f"#### {title} — {len(quiz.questions)} questions · {s['difficulty']}")
    for note in getattr(quiz, "validation_notes", []):
        if note.startswith("Repeat filter"):
            st.caption(note)
    with st.form(f"diag_form_{aid}"):
        answers: Dict[str, str] = {}
        for i, q in enumerate(quiz.questions, 1):
            with st.container(border=True):
                st.markdown(f"**Question {i}** · `{q.question_type}`")
                st.markdown(q.question)
                k = f"diag_{aid}_{q.question_id}"
                if q.question_type == "MCQ" and q.options:
                    letters = list(q.options.keys())
                    pick = st.radio("Your answer", letters, index=None, key=k,
                                    format_func=lambda L, o=q.options: f"{L}. {o[L]}")
                    answers[q.question_id] = pick or ""
                elif q.question_type == "True/False":
                    pick = st.radio("Your answer", ["True", "False"], index=None, key=k, horizontal=True)
                    answers[q.question_id] = pick or ""
                else:
                    answers[q.question_id] = st.text_input("Your answer", key=k)
        label = "✅ Submit Diagnostic" if kind == "diagnostic" else "✅ Submit Practice Quiz"
        submitted = st.form_submit_button(label, type="primary", width="stretch")
    slot = "active" if kind == "diagnostic" else "adaptive_active"
    if st.button("Cancel this " + ("diagnostic" if kind == "diagnostic" else "practice quiz"), key=f"diag_cancel_{aid}"):
        entry[slot] = None
        st.rerun()
    if submitted:
        unanswered = sum(1 for v in answers.values() if not str(v).strip())
        with st.spinner("Scoring your answers..."):
            evaluation = QuizEvaluator.evaluate_quiz(quiz=quiz, user_answers=answers, llm_service=llm_service)
            complete_attempt(entry, attempt, answers, evaluation, kind=kind)
        if unanswered:
            st.session_state.diag_notice = f"{unanswered} unanswered question(s) were scored as incorrect."
        st.rerun()


def _topic_chart(rows):
    try:
        import altair as alt
        df = pd.DataFrame(rows)
        df["level"] = df["status"].str.replace(" (tentative)", "", regex=False)
        df["label"] = df.apply(lambda r: f"{r['correct']}/{r['questions']} correct", axis=1)
        return (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("accuracy:Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("topic:N", sort="x", title=None),
                color=alt.Color("level:N", title="Status",
                                scale=alt.Scale(domain=list(_STATUS_COLORS), range=list(_STATUS_COLORS.values()))),
                tooltip=["topic", "accuracy", "label", "status"],
            )
            .properties(height=max(120, 38 * len(df)))
        )
    except Exception:
        return None


def _render_dashboard(attempt: Dict[str, Any], history: list, title: str = "3. Diagnostic results") -> None:
    a = attempt["analysis"]
    o = a["overall"]
    st.markdown(f"#### {title}")
    notice = st.session_state.pop("diag_notice", None)
    if notice:
        st.warning(notice)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Diagnostic score", f"{o['percentage']:.1f}%")
        c2.metric("Correct answers", f"{o['correct']} / {o['total_questions']}")
        c3.metric("Topics assessed", f"{len(a['topics'])} / {a['document_topic_count']}")
        c4.metric("Unmapped questions", a["unmapped_questions"])
    st.caption(ANSWER_KEY_NOTICE)

    rec = a["recommendation"]
    st.info(f"🎯 **Recommended next step:** {rec['message']}")

    if a["topics"]:
        st.markdown("##### Topic-wise performance")
        chart = _topic_chart(a["topics"])
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        col_s, col_d, col_w = st.columns(3)
        tentative = {r["topic"] for r in a["topics"] if "tentative" in r["status"]}
        for col, title, items in ((col_s, "🟢 Strong (≥75%)", a["strong_topics"]),
                                  (col_d, "🟠 Developing (50–74%)", a["developing_topics"]),
                                  (col_w, "🔴 Weak (<50%)", a["weak_topics"])):
            with col:
                st.markdown(f"**{title}**")
                if items:
                    for t in items:
                        st.markdown(f"- {t}" + (" *(tentative)*" if t in tentative else ""))
                else:
                    st.caption("None")
        if any("tentative" in r["status"] for r in a["topics"]):
            st.caption("*Tentative* = fewer than 2 questions on that topic; treat as an early signal.")
        table = pd.DataFrame(a["topics"])[["topic", "pages", "questions", "correct", "accuracy", "status"]]
        table["pages"] = table["pages"].apply(lambda p: ", ".join(map(str, p)) if p else "—")
        st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.warning("No question could be linked to a document topic, so no topic-wise scores are shown.")
    if a["not_assessed_topics"]:
        st.caption("Not assessed in this attempt: " + ", ".join(a["not_assessed_topics"]))

    if a["revision_concepts"]:
        st.markdown("##### Concepts to revise")
        for c in a["revision_concepts"]:
            src = f" — *{c['source']}*" if c["source"] else ""
            st.markdown(f"- **{c['topic']}:** {c['concept']}{src}")

    st.markdown("##### Question review")
    flt = st.radio("Show", ["Incorrect only", "All questions"], horizontal=True,
                   key=f"diag_filter_{attempt['attempt_id']}")
    reviews = a["reviews"] if flt == "All questions" else a["incorrect_questions"]
    if not reviews:
        st.success("No incorrect answers in this attempt.")
    for i, r in enumerate(reviews, 1):
        icon = "✅" if r["is_correct"] else ("🟡" if r["score"] > 0 else "❌")
        with st.expander(f"{icon} {r['question_id']} · {r['topic']} — {r['question'][:90]}"):
            st.markdown(f"**{r['question']}**")
            if r["options"]:
                for L, txt in r["options"].items():
                    mark = " ✅" if L == r["correct_answer"] else (" ← your answer" if L == r["user_answer"] else "")
                    st.markdown(f"- {L}. {txt}{mark}")
            st.markdown(f"**Your answer:** `{r['user_answer']}` · **Correct answer:** `{r['correct_answer']}` "
                        f"· **Score:** {r['score']:.1f}")
            if r.get("feedback") and r["question_type"] == "Short Answer":
                st.caption(r["feedback"])
            if r.get("explanation"):
                st.info(f"💡 {r['explanation']}")
            if r.get("evidence"):
                st.caption(f"📄 Source evidence: “{r['evidence']}”")
            meta = [f"📍 {r['source']}" if r["source"] else "📍 No verified page/section",
                    f"Topic mapping: {r['mapping_basis']}"]
            if STATUS_LABELS.get(r.get("verification_status") or ""):
                meta.append(STATUS_LABELS[r["verification_status"]])
            st.caption(" · ".join(meta))

    if len(history) > 1:
        st.markdown("##### Attempts on this document")
        st.dataframe(pd.DataFrame([{
            "Completed": h.get("completed"), "Questions": h["analysis"]["overall"]["total_questions"],
            "Difficulty": h["settings"]["difficulty"], "Score (%)": h["analysis"]["overall"]["percentage"],
            "Weak topics": ", ".join(h["analysis"]["weak_topics"]) or "—",
        } for h in history]), width="stretch", hide_index=True)


def render_diagnostic_tab(llm_service: Any, provider_name: str, provider_info: Dict[str, Any],
                          dataset_manager: Any) -> None:
    st.markdown('<div class="main-title">Diagnostic Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Measure what you already know across the whole document, '
                'then see topic-wise strengths, weaknesses and what to study next.</div>', unsafe_allow_html=True)
    store = st.session_state.setdefault("diagnostic_store", {})

    st.markdown("#### 1. Choose a document and settings")
    pdf_data, doc_name = _current_document()
    if pdf_data is None:
        st.session_state.learning_context = None
        st.info("Upload a PDF (here or in the Quiz Generator tab) to start a diagnostic assessment.")
        return
    fingerprint = document_fingerprint(pdf_data, doc_name)
    entry = get_document_store(store, fingerprint, doc_name)
    topics = extract_document_topics(pdf_data)
    # Shared with the Adaptive Learning tab (rendered later in the same script run)
    st.session_state.learning_context = {"fingerprint": fingerprint, "doc_name": doc_name,
                                         "pdf_data": pdf_data, "topics": topics}
    with st.expander(f"📑 Topics detected in this document ({len(topics)})"):
        if not topics:
            st.caption("No sections or pages could be detected; results will not be broken down by topic.")
        for t in topics:
            pages = f" — page(s) {', '.join(map(str, t['pages']))}" if t["pages"] else ""
            st.markdown(f"- **{t['name']}**{pages} *(from {t['basis']})*")

    live = provider_name != "demo" and provider_info.get("is_configured")
    if not live:
        st.warning("Live generation is not configured, so the diagnostic will use Demo Mode dataset questions, "
                   "which are not drawn from this PDF. Topic-wise results will be limited.")

    attempt: Optional[Dict[str, Any]] = entry.get("active")
    if attempt is None:
        with st.form("diag_settings"):
            c1, c2, c3 = st.columns([1, 1, 2])
            n = c1.number_input("Number of questions", min_value=3, max_value=30, value=10, step=1)
            difficulty = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
            types = c3.multiselect("Question types", ["MCQ", "True/False", "Short Answer"],
                                   default=["MCQ", "True/False"])
            start = st.form_submit_button("🩺 Start Diagnostic Assessment", type="primary", width="stretch")
        if start:
            if not types:
                st.error("Select at least one question type.")
            else:
                generator = QuizGenerator(dataset_manager, llm_service)
                progress = st.progress(0, text="Generating diagnostic questions...")

                def on_progress(current=0, total=0, msg="", stage="progress", **extra):
                    try:
                        progress.progress(max(0.0, min(1.0, current / total)) if total else 0.0, text=msg)
                    except Exception:
                        pass

                try:
                    with st.spinner("Building a whole-document diagnostic..."):
                        quiz = run_diagnostic(generator, pdf_data, int(n), difficulty, types,
                                              force_demo=not live, progress_callback=on_progress)
                    entry["active"] = new_attempt(quiz, topics, {"n": int(n), "difficulty": difficulty,
                                                                 "types": types, "provider": provider_name})
                    progress.empty()
                    st.rerun()
                except Exception as exc:
                    progress.empty()
                    show_generation_error(exc, "the diagnostic")
    else:
        _render_answer_form(entry, attempt, llm_service)

    if entry["attempts"]:
        st.markdown("---")
        history = entry["attempts"]
        idx = len(history) - 1
        if len(history) > 1:
            idx = st.selectbox("View attempt", list(range(len(history))), index=len(history) - 1,
                               format_func=lambda i: f"Attempt {i + 1} — {history[i].get('completed')} — "
                                                     f"{history[i]['analysis']['overall']['percentage']:.1f}%",
                               key="diag_attempt_select")
        _render_dashboard(history[idx], history)
        st.caption("➡️ Next: open the **📈 Adaptive Learning** tab to practise your weak topics "
                   "and track progress.")
