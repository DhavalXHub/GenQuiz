"""
app.py - GenQuiz: Adaptive Generative AI-Based Quiz Generation and Personalized Assessment System.

Main Streamlit Application:
- PDF Text Extraction & Validation (PyMuPDF) with topic passage prioritization
- Natural Language Prompt Interpretation (count, question types, difficulty, topic)
- Seed Dataset In-Context Guidance & Grounded LLM Generation
- Strict verification and harmonization of generated quizzes (counts, types, schemas)
- Robust Semantic Short-Answer Evaluation with LLM rubric and rule-based fallback
- Guaranteed Dark Mode & Light Mode UI Readability via Native Streamlit Containers
- Rule-Based Adaptive Assessment (Weak Topic Targeting)
- Academic Dataset Explorer, Integrity Validator & Provenance Hub
- PDF Assessment Report Export (ReportLab)
"""

from __future__ import annotations
import hashlib
import os
import time
from typing import Any, Dict, Optional
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Reload local environment variables
load_dotenv(override=True)

from dataset import DatasetManager
from pdf_processor import extract_text_from_pdf
from llm_service import LLMService
from quiz_generator import (
    QuizGenerator,
    parse_user_prompt,
    GeneratedQuiz,
    TopicMismatchError,
    format_question_source_label,
    extract_grounding_summary_data,
)
from quiz_evaluator import QuizEvaluator
from export_utils import generate_assessment_pdf
from conversational_agent import (
    get_initial_conversation_state,
    bound_conversation_history,
    compute_document_fingerprint,
    handle_document_change,
    handle_conversational_turn,
)
import perf_metrics

from answer_verifier import STATUS_LABELS as VERIFICATION_LABELS
from ui_messages import ANSWER_KEY_NOTICE, show_generation_error
from diagnostic_ui import render_diagnostic_tab
from adaptive_ui import render_adaptive_tab


def _store_perf_report(previous_report: Optional[Dict[str, Any]]) -> None:
    """Keep the timing report of a generation that ran in this script run (if any)."""
    report = perf_metrics.last_report()
    if report is not None and report is not previous_report:
        report = dict(report)
        report["pdf_extraction_s"] = st.session_state.get("pdf_extraction_s")
        st.session_state.perf_report = report

# Streamlit Page Setup
st.set_page_config(
    page_title="GenQuiz — Adaptive AI Quiz & Assessment",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS focused on headers, badges, and layout without breaking input contrast in dark mode
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.4rem;
    }
    .badge-demo {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #FDE68A;
    }
    .badge-live {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #A7F3D0;
    }
    .badge-local {
        background-color: #E0E7FF;
        color: #3730A3;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #C7D2FE;
    }
    .mode-callout-live {
        background-color: rgba(16, 185, 129, 0.12);
        border-left: 5px solid #10B981;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 12px 0 20px 0;
    }
    .mode-callout-local {
        background-color: rgba(79, 70, 229, 0.12);
        border-left: 5px solid #4F46E5;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 12px 0 20px 0;
    }
    .mode-callout-demo {
        background-color: rgba(245, 158, 11, 0.12);
        border-left: 5px solid #F59E0B;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 12px 0 20px 0;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "dataset_manager" not in st.session_state:
    st.session_state.dataset_manager = DatasetManager("genquiz_dataset.csv")

if "quiz" not in st.session_state:
    st.session_state.quiz = None

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}

if "extracted_pdf_data" not in st.session_state:
    st.session_state.extracted_pdf_data = None

if "prompt_input" not in st.session_state:
    st.session_state.prompt_input = (
        "Generate 5 questions about Transformers. "
        "Include 3 MCQs and 2 short-answer questions. "
        "Use medium difficulty and provide correct answers and explanations."
    )

if "conversation_state" not in st.session_state:
    st.session_state.conversation_state = get_initial_conversation_state()


# ==============================================================================
# SIDEBAR: CREDENTIALS & SYSTEM STATUS
# ==============================================================================
st.sidebar.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=64)
st.sidebar.title("GenQuiz System")
st.sidebar.markdown("**Adaptive AI Assessment Platform**")
st.sidebar.divider()

st.sidebar.subheader("⚙️ LLM Configuration")

provider_choice = st.sidebar.selectbox(
    "Target LLM Provider",
    options=[
        "Groq (Recommended - Fast & Free)",
        "OpenAI",
        "Fine-Tuned Local Model (QLoRA / PEFT)",
        "Demo Mode (Offline / Prewritten Dataset)"
    ],
    index=0
)

# API Key handling & local detection
api_key_input = ""
if "Groq" in provider_choice:
    provider_name = "groq"
    env_groq = os.getenv("GROQ_API_KEY", "").strip()
    api_key_input = st.sidebar.text_input(
        "Groq API Key",
        value=env_groq,
        type="password",
        placeholder="gsk_...",
        help="Free key available at https://console.groq.com. Stored in memory only."
    )
elif "OpenAI" in provider_choice:
    provider_name = "openai"
    env_openai = os.getenv("OPENAI_API_KEY", "").strip()
    api_key_input = st.sidebar.text_input(
        "OpenAI API Key",
        value=env_openai,
        type="password",
        placeholder="sk-...",
        help="Enter OpenAI key. Stored in memory only."
    )
elif "Fine-Tuned Local" in provider_choice:
    provider_name = "local"
else:
    provider_name = "demo"

# Initialize LLM Service with explicit provider check
llm_service = LLMService(
    provider=provider_name,
    api_key=api_key_input if provider_name in ["groq", "openai"] else None
)
provider_info = llm_service.get_active_provider_info()

# Credential / Adapter Status Card
st.sidebar.markdown("#### 🔒 Backend & Model Status")
if provider_name == "demo":
    st.sidebar.info("💡 **Mode: Demo Mode**\nUses verified records from `genquiz_dataset.csv`. Zero API key required.")
elif provider_name == "local":
    adapter_stat = provider_info.get("adapter_status", {})
    if adapter_stat.get("is_available"):
        import torch
        device_str = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
        st.sidebar.success(
            f"🟢 **Fine-Tuned Adapter Detected**\n\n"
            f"- **Base Model:** `{adapter_stat.get('base_model', 'Qwen/Qwen2.5-1.5B-Instruct')}`\n"
            f"- **LoRA Path:** `{adapter_stat.get('adapter_path')}`\n"
            f"- **Inference Device:** `{device_str}`\n"
            f"- **Precision:** "
            + ("4-bit NF4" if adapter_stat.get("load_in_4bit") else
               ("BF16/FP16, LoRA merged in memory" if adapter_stat.get("merge_lora") else "BF16/FP16, LoRA unmerged"))
            + "\n"
            f"- **Mode:** Zero API keys (Local PEFT)"
        )
    else:
        st.sidebar.warning(
            f"🟡 **LoRA Adapter Not Found Locally**\n\n"
            f"Expected at: `{adapter_stat.get('adapter_path', 'fine_tuned_adapter/')}`\n\n"
            "**Steps to activate:**\n"
            "1. Train adapter using `GenQuiz_FineTuning.ipynb` in Google Colab (free T4 GPU).\n"
            "2. Download `genquiz_lora_adapter.zip`.\n"
            "3. Extract to `fine_tuned_adapter/` in this project directory.\n\n"
            "*Or switch to Groq, OpenAI, or Demo Mode above.*"
        )
        with st.sidebar.expander("📖 Colab Fine-Tuning Guide"):
            st.markdown("""
            1. Open [Google Colab](https://colab.research.google.com).
            2. Upload `GenQuiz_FineTuning.ipynb` from this repo.
            3. Set Runtime to **T4 GPU**.
            4. Upload `data/train_sft.jsonl` and `data/val_sft.jsonl`.
            5. Run all cells (~4 min).
            6. Download the zip and extract to `D:\\GenQuiz\\fine_tuned_adapter\\`.
            """)
elif provider_info["is_configured"]:
    st.sidebar.success(
        f"🟢 **API Key Detected**\n\n"
        f"- **Provider:** `{provider_info['provider'].upper()}`\n"
        f"- **Model:** `{provider_info['model']}`\n"
        f"- **Masked Key:** `{provider_info['masked_key']}`\n"
        f"- **Source:** {provider_info['key_source']}"
    )
else:
    st.sidebar.warning(
        f"🔴 **No API Key Configured**\n\n"
        f"Live generation for `{provider_name.upper()}` is inactive.\n\n"
        "Enter your key above, or set in `.env`, or choose Demo Mode."
    )
    with st.sidebar.expander("🔑 How to get a free Groq Key"):
        st.markdown("""
        1. Visit **[console.groq.com/keys](https://console.groq.com/keys)**
        2. Sign up / Log in (free, no credit card required)
        3. Click **Create API Key**
        4. Paste into the **Groq API Key** box above, or save in `.env`:
           ```ini
           GROQ_API_KEY=gsk_your_key_here
           LLM_PROVIDER=groq
           ```
        """)

st.sidebar.divider()
st.sidebar.markdown("### 📊 Project Architecture")
st.sidebar.markdown("""
- **Dataset:** 50 Verified Seed Items
- **Extraction:** PyMuPDF Digital Parsing
- **Grounding:** Strict Document Constraints
- **Evaluation:** AI Semantic Rubric + Fallback
- **Adaptivity:** Cognitive Mastery Heuristics
""")


# ==============================================================================
# MAIN NAVIGATION TABS
# ==============================================================================
tab_quiz, tab_diag, tab_adaptive, tab_dataset, tab_about = st.tabs([
    "🎯 Quiz Generator & Assessment",
    "🩺 Diagnostic Assessment",
    "📈 Adaptive Learning",
    "📚 Our Dataset (Engineering & Quality)",
    "📖 Project Methodology & Architecture"
])


# ==============================================================================
# TAB 1: QUIZ GENERATOR & ASSESSMENT
# ==============================================================================
with tab_quiz:
    st.markdown('<div class="main-title">GenQuiz — Quiz Generation & Personalized Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload lecture slides or research papers, describe your desired quiz in natural language, and receive grounded, adaptive assessments.</div>', unsafe_allow_html=True)
    st.caption("**Workflow:** ① Upload a PDF below → ② generate a quiz here (form or chat), or measure what you know in "
               "**🩺 Diagnostic Assessment** → ③ practise weak topics and track progress in **📈 Adaptive Learning**.")

    # 1. Input Section: Upload & Prompt
    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.markdown("#### 1. Upload Source Document (PDF)")
        uploaded_file = st.file_uploader(
            "Select a text-based PDF file",
            type=["pdf"],
            help="PyMuPDF will extract readable text. Scanned image-only PDFs are flagged."
        )

        if uploaded_file is not None:
            pdf_bytes = uploaded_file.getvalue()
            _digest = hashlib.sha256(pdf_bytes).hexdigest()
            # Extract once per distinct upload; every other widget interaction reruns the
            # script and previously re-parsed the PDF each time.
            if st.session_state.get("main_pdf_digest") != _digest or st.session_state.extracted_pdf_data is None:
                with st.spinner("Extracting text via PyMuPDF..."):
                    _pdf_t0 = time.perf_counter()
                    st.session_state.extracted_pdf_data = extract_text_from_pdf(pdf_bytes)
                    st.session_state.pdf_extraction_s = round(time.perf_counter() - _pdf_t0, 4)
                    st.session_state.main_pdf_digest = _digest
            pdf_result = st.session_state.extracted_pdf_data

            # Document state isolation & change detection
            if pdf_result.get("is_valid"):
                doc_fp = compute_document_fingerprint(pdf_result, uploaded_file.name)
                doc_changed = handle_document_change(
                    st.session_state.conversation_state,
                    doc_fp,
                    uploaded_file.name,
                )
                if doc_changed:
                    # Cleanly isolate state: reset quiz and evaluation from previous document
                    st.session_state.quiz = None
                    st.session_state.evaluation = None
                    st.session_state.user_answers = {}

            if not pdf_result["is_valid"]:
                st.error(f"⚠️ {pdf_result['error_message']}")
            else:
                st.success(f"✅ Extracted {pdf_result['page_count']} pages ({pdf_result['final_char_count']} characters).")
                if pdf_result["truncated"]:
                    st.warning(f"ℹ️ Note: Document truncated to first {pdf_result['final_char_count']} characters to stay within model context limits.")
                
                with st.expander("📄 Document Text Preview"):
                    st.text(pdf_result["preview"])
        else:
            st.info("💡 Quick Demo Tip: You can test using the sample PDF at `D:\\GenQuiz\\sample_documents\\attention_and_transformers.pdf`.")

    with col2:
        st.markdown("#### 2. Quiz Specifications & Interaction")
        gen_tab_chat, gen_tab_form = st.tabs(["💬 Conversational Assistant", "📝 Classic Prompt Form"])

        with gen_tab_chat:
            # Scrollable chat message container
            with st.container(height=360):
                for msg in st.session_state.conversation_state.get("messages", []):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            # Quick action prompt shortcuts
            col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns([1, 1, 1, 1, 0.8])
            pending_chat_prompt = None

            with col_b1:
                if st.button("🎯 5 MCQs", width="stretch", help="Generate 5 MCQs from the document"):
                    pending_chat_prompt = "Generate 5 MCQs from this document"
            with col_b2:
                if st.button("⚡ Harder", width="stretch", help="Increase cognitive difficulty"):
                    pending_chat_prompt = "Make the questions more difficult"
            with col_b3:
                if st.button("➕ Add 3", width="stretch", help="Append 3 new questions"):
                    pending_chat_prompt = "Generate 3 additional questions"
            with col_b4:
                if st.button("🔄 T/F Quiz", width="stretch", help="Convert questions to True/False format"):
                    pending_chat_prompt = "Convert questions into True/False format"
            with col_b5:
                if st.button("🗑️ Reset", width="stretch", help="Reset conversation history"):
                    st.session_state.conversation_state = get_initial_conversation_state()
                    st.rerun()

            chat_input_val = st.chat_input("Ask GenQuiz to create, refine, explain, or expand...")
            if chat_input_val:
                pending_chat_prompt = chat_input_val

            if pending_chat_prompt:
                is_demo_mode = (
                    provider_name == "demo"
                    or not provider_info["is_configured"]
                    or ("Demo Mode" in st.session_state.get("generation_mode_radio", ""))
                )
                generator = QuizGenerator(st.session_state.dataset_manager, llm_service)

                chat_status = st.empty()
                _prev_perf = perf_metrics.last_report()
                with chat_status.status("Processing your conversational request...", expanded=True) as status:
                    def chat_progress(current=0, total=0, msg="", stage="progress", **extra):
                        status.write(f"⚡ {stage.title()}: {msg}")

                    assistant_msg, updated_quiz = handle_conversational_turn(
                        user_message=pending_chat_prompt,
                        conv_state=st.session_state.conversation_state,
                        generator=generator,
                        pdf_data=st.session_state.extracted_pdf_data,
                        current_quiz=st.session_state.quiz,
                        progress_callback=chat_progress,
                        force_demo=is_demo_mode,
                    )
                    status.update(label="Complete!", state="complete", expanded=False)

                chat_status.empty()
                _store_perf_report(_prev_perf)

                if updated_quiz is not None and updated_quiz is not st.session_state.quiz:
                    last_intent = st.session_state.conversation_state.get("last_intent")
                    if last_intent == "add_questions":
                        st.session_state.quiz = updated_quiz
                        st.session_state.evaluation = None
                    else:
                        st.session_state.quiz = updated_quiz
                        st.session_state.evaluation = None
                        st.session_state.user_answers = {}

                    # Synchronize prompt specifications with updated quiz
                    actual_q_count = len(updated_quiz.questions)
                    st.session_state.conversation_state["target_count"] = actual_q_count
                    st.session_state.prompt_input = (
                        f"Generate {actual_q_count} questions about {updated_quiz.topic}. "
                        f"Use {updated_quiz.difficulty} difficulty."
                    )

                st.rerun()

        with gen_tab_form:
            prompt_val = st.text_area(
                "Enter your quiz specifications:",
                key="prompt_input",
                height=130,
                help="Specify question count, topic focus, question types (MCQ, True/False, Short Answer), and difficulty."
            )

            # Prompt parser preview
            parsed_preview = parse_user_prompt(prompt_val)
            col_p1, col_p2, col_p3 = st.columns(3)
            preview_count = parsed_preview["count"]
            if st.session_state.quiz is not None and len(st.session_state.quiz.questions) > 0 and "count=5" in parsed_preview.get("defaults_applied", []):
                preview_count = len(st.session_state.quiz.questions)
            col_p1.metric("Questions", preview_count)
            col_p2.metric("Difficulty", parsed_preview["difficulty"])
            col_p3.metric("Topic Focus", parsed_preview["topic"][:14] + ("..." if len(parsed_preview["topic"]) > 14 else ""))

            if parsed_preview.get("type_counts"):
                counts_summary = ", ".join([f"{v} {k}" for k, v in parsed_preview["type_counts"].items()])
                st.caption(f"🎯 Requested Type Breakdown: **{counts_summary}**")

            if parsed_preview["defaults_applied"]:
                st.caption(f"Applied defaults for unspecified fields: {', '.join(parsed_preview['defaults_applied'])}")

            st.caption("ℹ️ Configure specifications above, then choose your engine below and click **🚀 Generate Quiz**.")

    # 2. Execution Mode Selection & Generation
    st.markdown("---")
    st.markdown("#### 3. Select Generation Engine")

    col_mode1, col_mode2 = st.columns([2, 1])
    with col_mode1:
        mode_options = [
            "🌐 Live Generation (Ground questions in PDF via Pretrained LLM)",
            "💾 Demo Mode (Use Verified Prewritten CSV Dataset Questions)"
        ]
        default_idx = 0 if provider_info["is_configured"] and provider_name != "demo" else 1
        selected_mode_label = st.radio(
            "Choose Generation Mode:",
            options=mode_options,
            index=default_idx,
            horizontal=True,
            key="generation_mode_radio",
        )
        is_live_requested = ("Live Generation" in selected_mode_label) and (provider_name != "demo")

    with col_mode2:
        has_valid_pdf = (
            st.session_state.extracted_pdf_data is not None and 
            bool(st.session_state.extracted_pdf_data.get("is_valid", False))
        )
        can_generate = has_valid_pdf or (not is_live_requested)
        generate_clicked = st.button(
            "🚀 Generate Quiz",
            type="primary",
            disabled=not can_generate,
            width="stretch"
        )

    if not can_generate:
        st.info("👆 Please upload a valid text PDF above to enable quiz generation.")

    # Validation: When Live Mode is requested but backend is not configured
    if generate_clicked and can_generate and is_live_requested and not provider_info["is_configured"]:
        if provider_name == "local":
            adapter_p = provider_info.get("adapter_status", {}).get("adapter_path", "fine_tuned_adapter")
            st.error(
                f"❌ **Fine-Tuned Local Model Selected, But Adapter Weights Not Found!**\n\n"
                f"The LoRA adapter directory `{adapter_p}` is missing or does not contain `adapter_config.json`.\n\n"
                "**How to proceed:**\n"
                "1. Open `GenQuiz_FineTuning.ipynb` in Google Colab (free T4 GPU).\n"
                "2. Run all cells to train the LoRA adapter on `genquiz_dataset.csv`.\n"
                "3. Download `genquiz_lora_adapter.zip` and extract into `fine_tuned_adapter/` in this project.\n"
                "4. Or, select **💾 Demo Mode** or Groq in the sidebar to generate immediately."
            )
        else:
            st.error(
                f"❌ **Live LLM Generation Requested, But No API Key Found!**\n\n"
                f"You selected Live Generation with **{provider_name.upper()}**, but no active API key was detected in `.env` or sidebar.\n\n"
                "**How to proceed:**\n"
                "1. Enter your API key in the sidebar on the left and click Generate again.\n"
                "2. Or, select **💾 Demo Mode** above to immediately test using our verified 50-item dataset."
            )

    elif generate_clicked and can_generate:
        generator = QuizGenerator(st.session_state.dataset_manager, llm_service)
        run_force_demo = (not is_live_requested)

        progress_container = st.container()
        progress_bar = progress_container.progress(0, text="Initializing quiz generation...")
        progress_status = progress_container.empty()
        progress_metrics = progress_container.empty()

        # Track progress state
        progress_tracker = {
            "succeeded": 0,
            "failed": 0,
            "retries": 0,
            "current_batch": 1,
            "total_batches": 1,
            "batch_count": 0,
        }

        def ui_progress(
            current: int = 0,
            total: int = 0,
            msg: str = "",
            stage: str = "progress",
            **extra: Any,
        ) -> None:
            try:
                # Update tracker counts
                if stage == "batch":
                    progress_tracker["current_batch"] = extra.get("batch_num", current)
                    progress_tracker["total_batches"] = extra.get("total_batches", total)
                    progress_tracker["batch_count"] = extra.get("batch_count", 0)
                elif stage == "validated":
                    progress_tracker["succeeded"] += 1
                elif stage == "retry":
                    progress_tracker["retries"] += 1
                elif stage == "failed":
                    progress_tracker["failed"] += 1
                elif stage == "summary":
                    if "succeeded" in extra:
                        progress_tracker["succeeded"] = extra["succeeded"]

                # Safe completion ratio (0.0 to 1.0)
                pct = 0.0
                if total > 0:
                    pct = max(0.0, min(1.0, float(current) / float(total)))

                # Stage badge representation
                stage_labels = {
                    "question": "⚙️ Generating",
                    "retry": "🔄 Retrying",
                    "validated": "✅ Validated",
                    "failed": "⚠️ Failed",
                    "batch": "📦 Batch In Progress",
                    "generating": "🌐 Requesting LLM",
                    "validating": "🔍 Validating Schema",
                    "demo": "💾 Retrieving Dataset",
                    "summary": "🎉 Finalizing",
                }
                stage_badge = stage_labels.get(stage, "⚡ Progress")

                progress_bar.progress(pct, text=f"{stage_badge} — {msg}")

                # Compact status and metrics row if multi-question/multi-batch
                b_info = ""
                if progress_tracker["total_batches"] > 1:
                    b_info = f"**Batch:** `{progress_tracker['current_batch']}/{progress_tracker['total_batches']}` &nbsp;|&nbsp; "

                m_parts = []
                if progress_tracker["succeeded"] > 0:
                    m_parts.append(f"✅ Succeeded: **{progress_tracker['succeeded']}**")
                if progress_tracker["retries"] > 0:
                    m_parts.append(f"🔄 Retries: **{progress_tracker['retries']}**")
                if progress_tracker["failed"] > 0:
                    m_parts.append(f"⚠️ Failed: **{progress_tracker['failed']}**")

                m_str = (" &nbsp;|&nbsp; ".join(m_parts)) if m_parts else ""
                metrics_text = f"{b_info}{m_str}".strip(" &nbsp;|&nbsp; ")
                if metrics_text:
                    progress_metrics.caption(metrics_text)

            except Exception:
                # Progress UI errors must never break quiz generation
                pass

        _prev_perf = perf_metrics.last_report()
        with st.spinner("Analyzing document, matching topic-relevant passages, and formulating questions..."):
            try:
                generated_quiz = generator.generate_quiz(
                    pdf_text_or_dict=st.session_state.extracted_pdf_data,
                    user_prompt=st.session_state.prompt_input,
                    force_demo=run_force_demo,
                    progress_callback=ui_progress,
                )
                progress_container.empty()
                st.session_state.quiz = generated_quiz
                st.session_state.evaluation = None
                st.session_state.user_answers = {}
                if "conversation_state" in st.session_state:
                    st.session_state.conversation_state["current_topic"] = generated_quiz.topic
                    st.session_state.conversation_state["current_difficulty"] = generated_quiz.difficulty
                    st.session_state.conversation_state["target_count"] = len(generated_quiz.questions)

                target_count_req = parsed_preview["count"]
                actual_count = len(generated_quiz.questions)
                if actual_count < target_count_req:
                    st.warning(
                        f"⚠️ **Partial Quiz Delivery**: Successfully generated and validated **{actual_count} of {target_count_req}** "
                        f"requested questions. Some questions could not be formulated or validated against the source context."
                    )
                else:
                    st.success(f"🎉 Quiz formulated and validated successfully! ({actual_count} questions)")

                if generated_quiz.validation_notes:
                    with st.expander("ℹ️ Generation & Validation Notes", expanded=False):
                        for note in generated_quiz.validation_notes:
                            st.markdown(f"- {note}")

            except TopicMismatchError as tme:
                progress_container.empty()
                st.error(
                    f"⚠️ **Topic Mismatch Detected!**\n\n"
                    f"{tme.warning}\n\n"
                    "**Policy**: Questions in PDF-Grounded mode must be grounded in the source document. "
                    f"The requested topic '{tme.topic}' was not found in the uploaded PDF.\n\n"
                    "**How to proceed:**\n"
                    f"1. **Upload a matching document:** Upload a PDF that covers '{tme.topic}'.\n"
                    "2. **Update your prompt:** Change your prompt to match the content of the current document.\n"
                    "3. **Use Demo Mode:** Select 'Demo Mode' in the sidebar to view verified seed dataset questions on this topic without PDF grounding."
                )
            except Exception as ex:
                progress_container.empty()
                show_generation_error(ex, "the quiz")
                with st.expander("🛠️ Troubleshooting Tips"):
                    st.markdown("""
                    - **Document Match:** Verify that the uploaded PDF contains material covering the requested topic.
                    - **API Key:** If using Groq or OpenAI, verify that the key entered in the sidebar is valid and has remaining quota.
                    - **Local Model:** Confirm that `fine_tuned_adapter/` is present if using the local model.
                    - **Demo Mode:** You can switch to **Demo Mode** to test the system with verified dataset questions without API credentials.
                    """)
        _store_perf_report(_prev_perf)

    # Optional performance breakdown of the most recent generation (collapsed by default)
    _perf = st.session_state.get("perf_report")
    if _perf:
        _meta = _perf.get("meta", {})
        with st.expander(f"⏱️ Performance Breakdown — last generation: {_perf['total_s']:.2f}s", expanded=False):
            _model_state = (
                "cold (model loaded during this run)" if _meta.get("model_cold_load")
                else ("warm (model already cached)" if _meta.get("provider") == "local" else "n/a")
            )
            st.caption(
                f"Provider: `{_meta.get('provider')}` · Model: `{_meta.get('model')}` · "
                f"Status: `{_meta.get('status')}` · Model state: {_model_state}"
                + (" · includes first CUDA inference in this process" if _meta.get("includes_first_inference_in_process") else "")
            )
            _counters = _perf.get("counters", {})
            _c1, _c2, _c3, _c4 = st.columns(4)
            _c1.metric("Requested", _meta.get("requested_count", "—"))
            _c2.metric("Delivered", _meta.get("delivered_count", "—"))
            _c3.metric("Retry attempts", _counters.get("retry_attempts", 0))
            _c4.metric("Batches / micro-batches", f"{_meta.get('local_batches', 1)} / {_counters.get('parallel_micro_batches', 0)}")
            _rows = list(_perf.get("stages", []))
            if _perf.get("pdf_extraction_s") is not None:
                _rows.insert(0, {"stage": "pdf_extraction (outside total, runs on upload/rerun)", "seconds": _perf["pdf_extraction_s"], "calls": 1, "pct_of_total": None})
            _rows.append({"stage": "unaccounted (UI callbacks, glue code)", "seconds": _perf.get("unaccounted_s", 0.0), "calls": None, "pct_of_total": None})
            st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)
            _extra = {k: v for k, v in _perf.get("wall", {}).items()}
            _extra.update({k: v for k, v in _counters.items() if k not in ("retry_attempts", "parallel_micro_batches")})
            for _k in ("lora_merged", "lora_merge_s", "lora_merge_error", "peak_gpu_allocated_mb", "peak_gpu_reserved_mb", "gpu_name", "error_type", "post_validation_rejected", "cloud_finish_reason"):
                if _k in _meta:
                    _extra[_k] = _meta[_k]
            if _extra:
                st.json(_extra, expanded=False)

    # 3. Quiz Player Section (Native Streamlit Containers for Perfect Theme Contrast)
    if st.session_state.quiz is not None:
        quiz: GeneratedQuiz = st.session_state.quiz
        st.markdown("---")

        # Mode Distinction Callout Banner
        if quiz.is_demo_mode:
            st.markdown(f"""
            <div class="mode-callout-demo">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <strong style="font-size: 1.1rem; color: #92400E;">💾 DEMO MODE (PREWRITTEN DATASET QUESTIONS)</strong>
                    <span class="badge-demo">Prewritten CSV Records</span>
                </div>
                <p style="margin: 6px 0 0 0; color: #78350F; font-size: 0.95rem;">
                    {quiz.generation_note}
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif "Fine-Tuned" in (quiz.generation_note or quiz.source_grounding):
            st.markdown(f"""
            <div class="mode-callout-local">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <strong style="font-size: 1.1rem; color: #312E81;">⚡ FINE-TUNED OPEN-SOURCE MODEL (QLORA)</strong>
                    <span class="badge-local">Local Model Grounded</span>
                </div>
                <p style="margin: 6px 0 0 0; color: #3730A3; font-size: 0.95rem;">
                    {quiz.generation_note}
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="mode-callout-live">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <strong style="font-size: 1.1rem; color: #065F46;">✨ LIVE AI GENERATION (GROUNDED IN PDF)</strong>
                    <span class="badge-live">Live LLM Grounded</span>
                </div>
                <p style="margin: 6px 0 0 0; color: #047857; font-size: 0.95rem;">
                    {quiz.generation_note}
                </p>
            </div>
            """, unsafe_allow_html=True)

        if quiz.topic_warning:
            st.warning(f"⚠️ **Topic Coverage Notice:** {quiz.topic_warning}")

        # Document Grounding & Coverage Summary
        summary_data = extract_grounding_summary_data(quiz)
        with st.expander("📍 Document Grounding & Coverage Summary", expanded=False):
            st.caption(f"ℹ️ *{summary_data['notice']}*")

            col_g1, col_g2 = st.columns([1, 1], gap="medium")

            with col_g1:
                st.markdown("##### 📑 Selected Document Sections")
                if summary_data["selected_sections"]:
                    sec_tags = " &nbsp;•&nbsp; ".join(f"`{s}`" for s in summary_data["selected_sections"])
                    st.markdown(f"**Tracked Sections ({len(summary_data['selected_sections'])}):**\n\n{sec_tags}")
                elif summary_data["is_demo_mode"]:
                    st.caption("Not applicable — Demo Mode loads prewritten dataset records.")
                else:
                    st.caption("No specific section headings detected; continuous context utilized.")

                st.markdown("##### 📄 Source Pages")
                st.markdown(f"**Source Pages:** {summary_data['page_summary']}")

            with col_g2:
                st.markdown("##### 🎯 Topic & Subtopic Coverage")
                if summary_data["coverage_items"]:
                    for item in summary_data["coverage_items"]:
                        st_raw = item["status"]
                        if st_raw == "Strong":
                            st_badge = "🟢 Strong"
                        elif st_raw == "Moderate":
                            st_badge = "🟡 Moderate"
                        else:
                            st_badge = "🔴 Insufficient"

                        m_cnt = item["match_count"]
                        pgs = item["matching_pages"]
                        pg_note = f" (Pages: {', '.join(str(p) for p in pgs)})" if pgs else ""
                        st.markdown(f"- **{item['topic']}**: {st_badge} — *{m_cnt} match(es)*{pg_note}")
                else:
                    st.markdown(f"**Primary Topic:** `{quiz.topic}`")
                    if summary_data["is_demo_mode"]:
                        st.caption("Coverage evaluated against verified seed dataset.")
                    else:
                        st.caption("General document context coverage applied.")

                if summary_data["missing_topics"]:
                    st.warning(f"⚠️ **Missing / Uncovered Subtopics:** {', '.join(summary_data['missing_topics'])}")
                elif summary_data["coverage_items"]:
                    st.success("✅ **All requested subtopics covered in source material.**")

            st.markdown("---")
            st.markdown("##### 🔍 Context Selection Method")
            st.caption(summary_data["context_method"])

        # Quiz Header Metadata
        col_q1, col_q2 = st.columns([3, 1])
        with col_q1:
            st.subheader(f"📝 {quiz.title}")
            st.markdown(f"**Topic Focus:** `{quiz.topic}` &nbsp;|&nbsp; **Difficulty:** `{quiz.difficulty}` &nbsp;|&nbsp; **Questions:** `{len(quiz.questions)}`")
        with col_q2:
            st.info(f"Dataset Exemplars Used: `{', '.join(quiz.dataset_example_ids[:3])}`")

        # Assessment Display Form
        with st.form("quiz_attempt_form"):
            for i, q in enumerate(quiz.questions, 1):
                # Native container ensures 100% theme-adaptive contrast in both Dark and Light modes
                with st.container(border=True):
                    source_label = format_question_source_label(q.source_page, q.source_section)

                    col_card_hdr1, col_card_hdr2 = st.columns([3, 1])
                    with col_card_hdr1:
                        st.markdown(f"##### Question {i} &nbsp;•&nbsp; `{q.question_type}` &nbsp;•&nbsp; *{q.difficulty}*")
                        if source_label:
                            st.caption(f"📍 **Source:** `{source_label}`")
                        _vlabel = VERIFICATION_LABELS.get(getattr(q, "verification_status", None) or "")
                        if _vlabel:
                            st.caption(_vlabel)
                    with col_card_hdr2:
                        if q.is_saved_dataset:
                            st.caption("💾 Saved CSV Item")
                        else:
                            st.caption("🤖 AI Grounded in PDF")

                    st.markdown(f"**{q.question}**")

                    ans_key = f"ans_{q.question_id}"

                    if q.question_type == "MCQ" and q.options:
                        opts_keys = list(q.options.keys())
                        opts_labels = [f"({k}) {q.options[k]}" for k in opts_keys]
                        
                        selected_opt = st.radio(
                            label="Select your answer:",
                            options=opts_labels,
                            key=ans_key,
                            index=None
                        )
                        if selected_opt:
                            letter = selected_opt[1]  # Extract letter from "(A) ..."
                            st.session_state.user_answers[q.question_id] = letter

                    elif q.question_type == "True/False":
                        tf_choice = st.radio(
                            label="Select True or False:",
                            options=["True", "False"],
                            key=ans_key,
                            index=None
                        )
                        if tf_choice:
                            st.session_state.user_answers[q.question_id] = tf_choice

                    elif q.question_type == "Short Answer":
                        sa_text = st.text_input(
                            label="Enter your answer (concise phrase):",
                            key=ans_key,
                            placeholder="Type concise answer here..."
                        )
                        if sa_text:
                            st.session_state.user_answers[q.question_id] = sa_text

            submit_quiz = st.form_submit_button("✅ Submit Answers & Evaluate", type="primary", width="stretch")

        if submit_quiz:
            with st.spinner("Evaluating responses using semantic assessment rubric..."):
                eval_result = QuizEvaluator.evaluate_quiz(
                    quiz=quiz,
                    user_answers=st.session_state.user_answers,
                    llm_service=llm_service
                )
                st.session_state.evaluation = eval_result
                st.rerun()

    # 4. Evaluation & Results Section (Guaranteed High Contrast in Dark & Light Modes)
    if st.session_state.evaluation is not None:
        eval_data = st.session_state.evaluation
        st.markdown("---")
        
        pct = eval_data["percentage"]
        pts = eval_data["earned_points"]
        tot = eval_data["total_questions"]
        status_label = "Passed ✅" if eval_data["passed"] else "Needs Practice ⚠️"

        # Native Score Banner via st.container(border=True)
        with st.container(border=True):
            col_b1, col_b2, col_b3 = st.columns(3)
            col_b1.metric("Earned Score", f"{pts:.1f} / {tot:.1f} pts")
            col_b2.metric("Percentage", f"{pct:.1f}%", delta="Passing (≥60%)" if eval_data["passed"] else "Below passing", delta_color="normal" if eval_data["passed"] else "inverse")
            col_b3.metric("Assessment Status", status_label)

        st.caption(ANSWER_KEY_NOTICE)

        # Performance breakdown tabs
        res_tab1, res_tab2 = st.tabs(["📋 Question-by-Question Solutions & Feedback", "🧠 Cognitive Mastery & Adaptive Guidance"])

        with res_tab1:
            for i, item in enumerate(eval_data["detailed_results"], 1):
                with st.container(border=True):
                    sc = item["score"]
                    if sc >= 0.8:
                        st.success(f"**Question {i}: Full Credit ({sc:.1f} / 1.0 pts)** — {item['question_type']} • *{item['topic']}*")
                    elif sc >= 0.3:
                        st.warning(f"**Question {i}: Partial Credit ({sc:.1f} / 1.0 pts)** — {item['question_type']} • *{item['topic']}*")
                    else:
                        st.error(f"**Question {i}: No Credit ({sc:.1f} / 1.0 pts)** — {item['question_type']} • *{item['topic']}*")

                    st.markdown(f"##### {item['question']}")

                    col_ans1, col_ans2 = st.columns(2)
                    with col_ans1:
                        st.markdown(f"**Your Answer:** `{item['user_answer']}`")
                    with col_ans2:
                        st.markdown(f"**Expected Answer:** `{item['correct_answer']}`")

                    # Display semantic feedback for Short Answer questions
                    if item["question_type"] == "Short Answer":
                        st.markdown(f"💬 **Semantic Feedback:** {item.get('feedback', '')}")
                        
                        id_concepts = item.get("key_concepts_identified", [])
                        miss_concepts = item.get("key_concepts_missed", [])
                        if id_concepts:
                            st.markdown(f"✅ *Key concepts identified:* {', '.join(id_concepts)}")
                        if miss_concepts:
                            st.markdown(f"⚠️ *Key concepts missed:* {', '.join(miss_concepts)}")

                    st.info(f"💡 **Document Explanation:** {item['explanation']}")
                    if item.get("evidence"):
                        st.caption(f"📄 **Source evidence:** “{item['evidence']}”")
                    src_label = format_question_source_label(item.get("source_page"), item.get("source_section"))

                    if src_label:
                        st.caption(f"📍 **Source:** `{src_label}` &nbsp;|&nbsp; Evaluator: {item.get('evaluator_label')} &nbsp;|&nbsp; Target Difficulty: {item['difficulty']}")
                    else:
                        st.caption(f"Evaluator: {item.get('evaluator_label')} &nbsp;|&nbsp; Target Difficulty: {item['difficulty']}")

        with res_tab2:
            st.markdown("#### Topic Mastery Analysis")
            topic_df = pd.DataFrame(eval_data["topic_summary"])
            st.dataframe(topic_df, width="stretch", hide_index=True)

            col_ad1, col_ad2 = st.columns(2)
            with col_ad1:
                st.markdown("##### 🟢 Mastered Areas (Accuracy ≥ 75%)")
                if eval_data["strong_topics"]:
                    for t in eval_data["strong_topics"]:
                        st.markdown(f"- **{t}**")
                else:
                    st.caption("No topics reached 75% accuracy yet. Continued revision recommended.")

            with col_ad2:
                st.markdown("##### 🔴 Weak / Reinforcement Areas (Accuracy < 75%)")
                if eval_data["weak_topics"]:
                    for t in eval_data["weak_topics"]:
                        st.markdown(f"- **{t}**")
                else:
                    st.caption("Great job! No weak topic areas detected.")

            # Rule-Based Adaptive Recommendation
            adapt = eval_data["adaptive_recommendation"]
            st.markdown("---")
            st.markdown("#### 🎯 Rule-Based Adaptive Next Steps")
            st.info(f"**Cognitive Guidance:** {adapt['rationale']}")
            st.markdown(f"**Recommended Prompt:** `{adapt['suggested_prompt']}`")

            col_action1, col_action2 = st.columns([1, 1])
            with col_action1:
                if st.button("🔄 Generate Targeted Quiz on Weak Topics", type="primary", width="stretch"):
                    st.session_state.prompt_input = adapt["suggested_prompt"]
                    st.session_state.quiz = None
                    st.session_state.evaluation = None
                    st.rerun()

            with col_action2:
                # Build the report once per evaluation rather than on every rerun
                _cached_report = st.session_state.get("report_pdf_cache") or {}
                if _cached_report.get("eval_id") != id(eval_data):
                    _cached_report = {"eval_id": id(eval_data),
                                      "bytes": generate_assessment_pdf(st.session_state.quiz, eval_data)}
                    st.session_state.report_pdf_cache = _cached_report
                pdf_bytes = _cached_report["bytes"]
                st.download_button(
                    label="📥 Download Assessment Report (PDF)",
                    data=pdf_bytes,
                    file_name="GenQuiz_Assessment_Report.pdf",
                    mime="application/pdf",
                    width="stretch"
                )


# ==============================================================================
# TAB: DIAGNOSTIC ASSESSMENT (topic-wise knowledge analysis)
# ==============================================================================
with tab_diag:
    render_diagnostic_tab(llm_service, provider_name, provider_info, st.session_state.dataset_manager)

# Must render after the Diagnostic tab: it uses the document chosen there (learning_context)
with tab_adaptive:
    render_adaptive_tab(llm_service, provider_name, provider_info, st.session_state.dataset_manager)


# ==============================================================================
# TAB 2: OUR DATASET (ENGINEERING & QUALITY)
# ==============================================================================
with tab_dataset:
    st.markdown('<div class="main-title">GenQuiz Verified Seed Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">A transparent, validated academic dataset of 50 Generative AI seed questions used to format and guide in-context LLM generation.</div>', unsafe_allow_html=True)

    dm: DatasetManager = st.session_state.dataset_manager
    report = dm.validation_report

    # Metric Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", report.get("total_records", 0))
    m2.metric("Subjects", len(report.get("subject_distribution", {})))
    m3.metric("Distinct Topics", len(report.get("topic_distribution", {})))
    m4.metric("MCQs", report.get("question_type_distribution", {}).get("MCQ", 0))
    m5.metric("Integrity Check", "100% Passed" if report.get("is_valid") else "Warning")

    st.markdown("---")

    # Dataset Distribution Charts
    c_dist1, c_dist2 = st.columns(2)
    with c_dist1:
        st.markdown("##### Question Type Distribution")
        type_df = pd.DataFrame(list(report.get("question_type_distribution", {}).items()), columns=["Type", "Count"])
        st.bar_chart(type_df.set_index("Type"))

    with c_dist2:
        st.markdown("##### Difficulty Distribution")
        diff_df = pd.DataFrame(list(report.get("difficulty_distribution", {}).items()), columns=["Difficulty", "Count"])
        st.bar_chart(diff_df.set_index("Difficulty"))

    # Bloom Taxonomy Distribution
    st.markdown("##### Bloom's Taxonomy Cognitive Levels")
    bloom_df = pd.DataFrame(list(report.get("bloom_distribution", {}).items()), columns=["Cognitive Level", "Count"])
    st.bar_chart(bloom_df.set_index("Cognitive Level"))

    st.markdown("---")

    # Search & Filterable Dataset Explorer
    st.markdown("### 🔍 Searchable Dataset Explorer")
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    
    with f_col1:
        topic_options = ["All"] + sorted(list(report.get("topic_distribution", {}).keys()))
        selected_topic = st.selectbox("Filter Topic", topic_options)
    
    with f_col2:
        type_options = ["All"] + sorted(list(report.get("question_type_distribution", {}).keys()))
        selected_type = st.selectbox("Filter Question Type", type_options)

    with f_col3:
        diff_options = ["All", "Easy", "Medium", "Hard"]
        selected_diff = st.selectbox("Filter Difficulty", diff_options)

    with f_col4:
        search_kw = st.text_input("Keyword Search", placeholder="e.g. transformer, attention...")

    filtered_df = dm.filter_records(
        topic=selected_topic,
        question_type=selected_type,
        difficulty=selected_diff,
        search_query=search_kw
    )

    st.caption(f"Showing {len(filtered_df)} of {len(dm.df)} verified records")
    st.dataframe(
        filtered_df[["question_id", "topic", "question", "question_type", "correct_answer", "difficulty", "bloom_level"]],
        width="stretch",
        hide_index=True
    )

    # Detailed Record Inspection
    with st.expander("🔬 Inspect Full Record Details (JSON / Field View)"):
        selected_qid = st.selectbox("Select Question ID to Inspect", options=filtered_df["question_id"].tolist() if not filtered_df.empty else [])
        if selected_qid:
            record_row = dm.df[dm.df["question_id"] == selected_qid].iloc[0].to_dict()
            st.json(record_row)

    # Dataset Validation & Provenance Report Download
    st.markdown("---")
    st.markdown("### 📋 Academic Integrity & Verification Report")
    
    rep_col1, rep_col2 = st.columns([2, 1])
    with rep_col1:
        st.markdown("""
        **Verification Summary:**
        - **Schema:** All 16 standardized columns validated with Pydantic.
        - **Uniqueness:** 0 duplicate question IDs, 0 duplicate question strings.
        - **MCQ Alignment:** 100% of multiple-choice answers verified to match supplied options (A, B, C, D).
        - **True/False Constraints:** Strict boolean values enforced.
        - **In-Context Guidance:** 2-3 matched records are injected into the LLM system prompt to guide schema, tone, and depth without copying content.
        """)
    with rep_col2:
        md_report = dm.generate_markdown_report()
        st.download_button(
            label="📥 Download Validation Report (.md)",
            data=md_report,
            file_name="dataset_validation_report.md",
            mime="text/markdown",
            width="stretch"
        )
        st.download_button(
            label="📥 Download Dataset CSV",
            data=dm.df.to_csv(index=False),
            file_name="genquiz_dataset.csv",
            mime="text/csv",
            width="stretch"
        )


# ==============================================================================
# TAB 3: PROJECT METHODOLOGY & ARCHITECTURE
# ==============================================================================
with tab_about:
    st.markdown('<div class="main-title">Project Architecture & Methodology</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🏛️ System Architecture Workflow
    
    ```
    [Uploaded PDF Document] --------> (PyMuPDF Extraction & Topic Passage Prioritization)
                                                │
                                                ▼
    [User Natural-Language Prompt] ----> (Regex & Semantic Heuristic Parser)
                                                │
                                                ▼
    [genquiz_dataset.csv (50 Seed Qs)] -> (Dataset In-Context Retrieval: Matched Few-Shot Examples)
                                                │
                                                ▼
    [Pretrained LLM (Groq / OpenAI)] <── (Authoritative Document Grounding + Few-Shot Prompt)
                                                │
                                                ▼
                                    (Pydantic Structured JSON Validation & Harmonization)
                                                │
                                                ▼
                                    (Interactive Quiz Player - Theme Adaptive)
                                                │
                                                ▼
                        (Semantic Short-Answer Evaluator + Deterministic MCQ Scorer)
                                                │
                                                ▼
                                    (Rule-Based Adaptive Mastery & Follow-Up Quiz)
    ```

    ---

    ### 🔑 Key Architectural Decisions

    1. **PDF Grounding over Vector Databases:**
       - Rather than introducing heavyweight vector databases (ChromaDB, Pinecone) or embedding models which require separate compute or paid APIs, GenQuiz performs direct PyMuPDF text extraction with page preservation.
       - The extracted text is injected as the authoritative source of truth, constraining the LLM to test solely what is taught in the document.

    2. **Role of `genquiz_dataset.csv` (Dataset Engineering):**
       - The 50-question curated dataset serves as an academic benchmark and few-shot formatting guide.
       - Matching records are dynamically fetched via topic and question-type filters and injected into the LLM's system prompt.
       - The LLM is instructed: *"Do not copy dataset questions. Emulate the pedagogical framing and schema while formulating novel questions grounded in the PDF."*
       - When no API key is provided, the system enters **Demo Mode**, transparently serving verified dataset records.

    3. **Semantic Short-Answer Rubric Evaluation:**
       - Rather than rigid string comparison that penalizes correct answers with different wording, GenQuiz leverages LLM-assisted semantic evaluation with a structured 3-tier rubric (Full Credit 1.0, Partial Credit 0.5, No Credit 0.0).
       - When offline or if API calls fail, an automatic transparent fallback evaluates substantive token/root overlap.

    4. **Rule-Based Adaptive Assessment:**
       - Rather than a complex black-box recommendation model, GenQuiz implements an interpretable cognitive mastery heuristic.
       - If a student's accuracy on a topic falls below 75%, it is flagged as a "Weak Area".
       - The system generates an automated follow-up prompt specifically targeting weak topics with foundational difficulty and step-by-step explanations.
    """)
