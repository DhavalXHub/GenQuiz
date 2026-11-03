"""
adaptive_ui.py - Streamlit view for Adaptive Learning (personalized practice + progress).

Uses the document chosen in the Diagnostic Assessment tab (st.session_state.learning_context)
and the same per-document store, so diagnostic and adaptive histories stay together per PDF
but in separate lists. History lives in Streamlit session state only: it is kept while
switching tabs, but is lost when the browser session resets or the app restarts.
"""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from adaptive import (
    compute_progress,
    plan_adaptive_quiz,
    rank_practice_topics,
    recommend_difficulty,
    recommended_topics,
    run_adaptive_quiz,
)
from diagnostic import get_document_store, new_attempt
from diagnostic_ui import _render_answer_form, _render_dashboard
from quiz_generator import QuizGenerator
from ui_messages import show_generation_error

_PROGRESS_COLORS = {"Diagnostic": "#94a3b8", "Latest": "#2563eb"}


def _fmt_pct(v):
    return "—" if v is None else f"{v:.0f}%"


def _progress_chart(rows):
    try:
        import altair as alt
        data = []
        for r in rows:
            if r["diagnostic"] is not None:
                data.append({"topic": r["topic"], "series": "Diagnostic", "accuracy": r["diagnostic"]})
            if r["latest"] is not None and r["attempts"] > 1:
                data.append({"topic": r["topic"], "series": "Latest", "accuracy": r["latest"]})
        if not data:
            return None
        df = pd.DataFrame(data)
        return (
            alt.Chart(df).mark_bar()
            .encode(
                y=alt.Y("topic:N", title=None),
                x=alt.X("accuracy:Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
                yOffset="series:N",
                color=alt.Color("series:N", title=None,
                                scale=alt.Scale(domain=list(_PROGRESS_COLORS), range=list(_PROGRESS_COLORS.values()))),
                tooltip=["topic", "series", "accuracy"],
            )
            .properties(height=max(140, 52 * len({d["topic"] for d in data})))
        )
    except Exception:
        return None


def _render_progress(entry: Dict[str, Any], topics: list) -> None:
    p = compute_progress(entry, topics)
    st.markdown("#### Learning progress")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial diagnostic", _fmt_pct(p["initial_diagnostic_score"]))
    c2.metric("Latest practice quiz", _fmt_pct(p["latest_adaptive_score"]))
    c3.metric("Diagnostic attempts", p["diagnostic_attempts"])
    c4.metric("Practice attempts", p["adaptive_attempts"])
    st.caption("Overall scores of different quizzes cover different topics and difficulty; "
               "the topic table below is the like-for-like comparison. Progress is measured against "
               "AI-generated answer keys, which can occasionally be wrong.")

    chart = _progress_chart(p["topics"])
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    table = pd.DataFrame([{
        "Topic": r["topic"], "Diagnostic": _fmt_pct(r["diagnostic"]), "Latest": _fmt_pct(r["latest"]),
        "Change": "—" if r["change"] is None else f"{r['change']:+.0f} pp",
        "Attempts": r["attempts"], "Progress": r["progress"],
    } for r in p["topics"]])
    st.dataframe(table, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**📈 Improved**")
        st.markdown("\n".join(f"- {t}" for t in p["improved"]) or "_None yet_")
    with col_b:
        st.markdown("**🔁 Still needs attention (<75%)**")
        st.markdown("\n".join(f"- {t}" for t in p["needs_attention"]) or "_None_")
    st.info(f"🎯 **Recommended next:** {p['next_message']}")

    with st.expander(f"🗂️ Learning history ({len(p['history'])} attempts)"):
        if p["history"]:
            st.dataframe(pd.DataFrame(p["history"]), width="stretch", hide_index=True)
        else:
            st.caption("No completed attempts yet.")


def render_adaptive_tab(llm_service: Any, provider_name: str, provider_info: Dict[str, Any],
                        dataset_manager: Any) -> None:
    st.markdown('<div class="main-title">Adaptive Learning</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Practise the topics your diagnostic showed you struggle with, '
                'then track how your topic scores change.</div>', unsafe_allow_html=True)
    st.caption("ℹ️ Learning history is stored in this browser session only. It is kept while you switch "
               "tabs but is lost if the session resets or the app restarts.")

    ctx = st.session_state.get("learning_context")
    if not ctx:
        st.info("Choose a document in the 🩺 Diagnostic Assessment tab and complete a diagnostic first.")
        return
    store = st.session_state.setdefault("diagnostic_store", {})
    entry = get_document_store(store, ctx["fingerprint"], ctx["doc_name"])
    topics = ctx["topics"]
    st.caption(f"Document: **{ctx['doc_name'] or 'uploaded PDF'}**")
    if not entry["attempts"]:
        st.info("Complete a Diagnostic Assessment on this document first; practice is personalised from its results.")
        return
    if not topics:
        st.warning("No sections or pages were detected in this document, so topic-targeted practice is unavailable.")
        return

    live = provider_name != "demo" and provider_info.get("is_configured")
    attempt = entry.get("adaptive_active")

    if attempt is None:
        st.session_state.adaptive_notices = []  # notices belong to the quiz that was just generated
        ranked = rank_practice_topics(entry, topics)
        st.markdown("#### 1. Choose topics to practise")
        st.dataframe(pd.DataFrame([{
            "Topic": r["topic"], "Pages": ", ".join(map(str, r["pages"])) or "—",
            "Questions answered": r["questions"], "Latest accuracy": _fmt_pct(r["accuracy"]), "Status": r["status"],
        } for r in ranked]), width="stretch", hide_index=True)
        if any(not r["sufficient"] and r["level"] for r in ranked):
            st.caption("*Tentative* = fewer than 2 answered questions on that topic.")

        default = recommended_topics(ranked)
        if not default:
            st.success("No Weak or Developing topics on current evidence. You can still practise any topic below.")
        names = [r["topic"] for r in ranked]
        selected_names = st.multiselect("Topics to practise", names, default=default, key="adaptive_topics",
                                        help="Recommended: your weakest assessed topic.")
        by_name = {t["name"]: t for t in topics}
        selected = [by_name[n] for n in selected_names]
        for t in selected:
            with st.expander(f"📖 {t['name']} — page(s) {', '.join(map(str, t['pages'])) or 'n/a'}"):
                st.write(t["text"][:900] + ("…" if len(t["text"]) > 900 else ""))

        rec_diff, rationale = recommend_difficulty(entry, selected_names) if selected_names else ("Medium", "")
        with st.form("adaptive_settings"):
            c1, c2, c3 = st.columns([1, 1, 2])
            n = c1.number_input("Number of questions", min_value=1, max_value=20, value=5, step=1)
            difficulty = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"],
                                      index=["Easy", "Medium", "Hard"].index(rec_diff))
            types = c3.multiselect("Question types", ["MCQ", "True/False", "Short Answer"],
                                   default=["MCQ", "True/False"])
            if rationale:
                st.caption(f"Recommended difficulty **{rec_diff}**: {rationale}")
            go = st.form_submit_button("🎯 Generate Adaptive Quiz", type="primary", width="stretch")

        if go:
            plan = plan_adaptive_quiz(selected, int(n))
            if not selected:
                st.error("Select at least one topic.")
            elif not types:
                st.error("Select at least one question type.")
            elif not live:
                st.warning("Adaptive practice needs live generation (local model, Groq or OpenAI) so questions come "
                           "from the selected PDF sections. Demo Mode dataset questions are not PDF-grounded.")
            elif plan["count"] == 0:
                st.warning(plan["message"] + " " + "; ".join(f"{a}: {b}" for a, b in plan["skipped"]))
            else:
                # Shown after the rerun that follows generation, so the student sees why fewer were made
                notices = ([plan["message"]] if plan["message"] else []) + [
                    f"Skipped {name}: {reason}." for name, reason in plan["skipped"]]
                progress = st.progress(0, text="Generating your practice quiz...")

                def on_progress(current=0, total=0, msg="", stage="progress", **extra):
                    try:
                        progress.progress(max(0.0, min(1.0, current / total)) if total else 0.0, text=msg)
                    except Exception:
                        pass

                try:
                    with st.spinner("Generating questions from the selected sections..."):
                        quiz = run_adaptive_quiz(
                            QuizGenerator(dataset_manager, llm_service), entry, plan["usable"], plan["count"],
                            difficulty, types, has_page_numbers=ctx["pdf_data"].get("has_page_numbers"),
                            progress_callback=on_progress)
                    entry["adaptive_active"] = new_attempt(quiz, topics, {
                        "n": plan["count"], "difficulty": difficulty, "types": types, "provider": provider_name,
                        "topics": [t["name"] for t in plan["usable"]], "recommended_difficulty": rec_diff})
                    st.session_state.adaptive_notices = notices
                    progress.empty()
                    st.rerun()
                except Exception as exc:
                    progress.empty()
                    show_generation_error(exc, "the practice quiz")
    else:
        st.markdown("#### 2. Practice quiz on: " + ", ".join(attempt["settings"].get("topics", [])))
        for notice in st.session_state.get("adaptive_notices") or []:
            st.info(notice)
        _render_answer_form(entry, attempt, llm_service, kind="adaptive")

    if entry["adaptive_attempts"]:
        st.markdown("---")
        last = entry["adaptive_attempts"][-1]
        _render_dashboard(last, [], title="Latest practice results — " + ", ".join(last["settings"].get("topics", [])))

    st.markdown("---")
    _render_progress(entry, topics)
