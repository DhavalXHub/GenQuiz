# GenQuiz 2.0 — Hardware-Accelerated, Document-Grounded Assessment & Learning Intelligence Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![HuggingFace PEFT](https://img.shields.io/badge/PEFT-LoRA-yellow.svg)](https://github.com/huggingface/peft)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Groq Cloud](https://img.shields.io/badge/Groq-API-F55036.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/Tests-356%20Passed-brightgreen.svg)](#q-testing-and-reliability)

GenQuiz 2.0 is an academic Generative AI assessment engineering platform designed to automatically synthesize rigorous, document-grounded quizzes directly from educational and technical PDF documents. It bridges the gap between raw document ingestion and pedagogical assessment by combining **lexical BM25 information retrieval**, **Maximal Marginal Relevance (MMR) passage diversity**, a **locally hosted fine-tuned open-source Large Language Model (Qwen2.5-1.5B-Instruct + LoRA adapter)** running with **parallel micro-batching on consumer GPUs**, and high-throughput **Cloud LLM generation via Groq and OpenAI**.

---

## Table of Contents

- [A. Project Overview](#a-project-overview)
- [B. Problem Statement and Motivation](#b-problem-statement-and-motivation)
- [C. Features](#c-features)
- [D. Technology Stack](#d-technology-stack)
- [E. System Architecture](#e-system-architecture)
- [F. Models Used](#f-models-used)
  - [1. Local Base Model](#1-local-base-model)
  - [2. LoRA Fine-Tuning & PEFT Architecture](#2-lora-fine-tuning--peft-architecture)
  - [3. Quantization Analysis: BF16 vs. NF4](#3-quantization-analysis-bf16-vs-nf4)
  - [4. Cloud LLM Architecture (Groq & OpenAI)](#4-cloud-llm-architecture-groq--openai)
  - [5. Comparative Model Matrix](#5-comparative-model-matrix)
- [G. Dataset Engineering & SFT Corpus](#g-dataset-engineering--sft-corpus)
- [H. PDF Processing & Retrieval Pipeline](#h-pdf-processing--retrieval-pipeline)
- [I. Question Generation, Schema Validation & Reliability](#i-question-generation-schema-validation--reliability)
- [J. Conversational Quiz Assistant (8 Intent Architecture)](#j-conversational-quiz-assistant-8-intent-architecture)
- [K. Quiz Evaluation & Cognitive Mastery Tracking](#k-quiz-evaluation--cognitive-mastery-tracking)
- [K2. Diagnostic Assessment, Adaptive Learning & Answer Verification](#k2-diagnostic-assessment-adaptive-learning--answer-verification)
- [L. Project Folder Structure](#l-project-folder-structure)
- [M. Hardware & Software Requirements](#m-hardware--software-requirements)
- [N. Installation & Setup Guide](#n-installation--setup-guide)
- [O. Step-by-Step User Guide](#o-step-by-step-user-guide)
- [P. Empirical Performance Benchmarks](#p-empirical-performance-benchmarks)
- [Q. Testing and Reliability](#q-testing-and-reliability)
- [R. Limitations and Future Scope](#r-limitations-and-future-scope)
- [S. Security, Secrets & Privacy Architecture](#s-security-secrets--privacy-architecture)
- [T. Conclusion](#t-conclusion)
- [U. Viva Preparation Appendix (20 Technical Q&A)](#u-viva-preparation-appendix-20-technical-qa)

---

## A. Project Overview

### What is GenQuiz 2.0?
**GenQuiz 2.0** is an intelligent assessment generation and evaluation system that reads arbitrary syllabus documents, textbooks, lecture slide exports, or research papers in PDF format and generates structured, pedagogically sound, multi-format assessments (Multiple Choice, True/False, and Short Answer).

### What Problem Does it Solve?
Manual quiz creation is notoriously labor-intensive for educators and often disconnected from specific syllabus materials for students. Generic AI generators frequently hallucinate facts or produce surface-level questions detached from the actual uploaded text. GenQuiz 2.0 solves this by enforcing **strict bidirectional provenance attribution**, pinning every generated question, option, answer, and explanation to explicit page and section markers extracted from the source PDF.

### What Makes it Different from a Basic MCQ Generator?
Unlike simple wrappers around commercial APIs that prompt an LLM to "generate 5 MCQs":
1. **Tri-Engine Execution:** Runs completely offline using a **fine-tuned local Qwen2.5-1.5B model** with LoRA weights, via ultra-fast cloud inference on **Groq**, or via an offline **verified academic seed dataset**.
2. **Hardware-Accelerated Batched Inference:** Implements true tensor-level parallel micro-batching ($B=4$) with left-padded causal inference, type-calibrated token budgets, and KV-cache management, delivering up to **2.30x speedups** on consumer 6 GB laptop GPUs.
3. **Multi-Tier Semantic & Lexical Guardrails:** Employs Pydantic schema validation, distractor collision checks, placeholder rejection, and semantic alignment checks that verify the answer actually addresses the question asked.
4. **Interactive Conversational AI:** Incorporates an 8-intent conversational agent capable of refining quizzes, increasing difficulty, adding questions, explaining answers, and executing document Q&A through natural dialogue.
5. **Semantic Evaluation & Adaptive Learning:** Grades short-answer student responses semantically using an LLM rubric backed by a deterministic keyword fallback, identifying cognitive weak areas ($<75\%$ accuracy) and recommending targeted practice.

---

## B. Problem Statement and Motivation

Creating quality assessments requires balancing several competing pedagogical demands:
- **Time Inefficiency:** Educators spend hours reading course materials, writing questions, creating three plausible but incorrect distractors for MCQs, and drafting answer keys.
- **Hallucination Risk in Generic LLMs:** Standard frontier LLMs often answer from pre-training memory rather than the assigned textbook edition or course notes, testing concepts the students were never taught.
- **Distractor Quality & Question Repetition:** Naive question generators produce repetitive items that test the same paragraph repeatedly or create obvious, non-viable distractors (`All of the above`, `None`, empty options).
- **Format Rigidity:** Most tools generate only multiple-choice questions, ignoring True/False conceptual verification and Short Answer recall synthesis.
- **Absence of Immediate Automated Feedback:** Students practicing on their own need immediate explanations of *why* an option is wrong and which specific page in the course notes discusses the concept.

GenQuiz 2.0 addresses these challenges through a deterministic retrieval engine (PyMuPDF + BM25 + MMR), strict schema guardrails, and fine-tuned structured causal language modeling.

---

## C. Features

| Feature Module | Internal Mechanism | Technical Purpose |
|---|---|---|
| **PDF Extraction & Layout Analysis** | PyMuPDF (`fitz`) page extraction with font-size histogram heading detection and header/footer filtering. | Converts unstructured binary PDFs into clean, paginated, section-demarcated text blocks. |
| **BM25 Passage Ranking** | Okapi BM25 scoring with technical keyword weighting and heading bonuses. | Ranks passages by relevance to user query, preventing off-topic question formulation. |
| **MMR Passage Diversity** | Maximal Marginal Relevance ($\lambda=0.65$) using lexical Jaccard distance penalties. | Prevents redundant passage selection, ensuring questions cover diverse sections across the PDF. |
| **Tri-Engine LLM Support** | Abstracted `LLMService` supporting Fine-Tuned Local Model, Groq LPUs, OpenAI, and Demo Mode. | Ensures zero-dependency offline privacy or ultra-fast cloud generation according to user needs. |
| **Fine-Tuned Local Inference** | Qwen2.5-1.5B-Instruct + LoRA adapter running in native BF16 with parallel micro-batching ($B=4$). | Delivers private, zero-cost, local GPU inference on hardware with as little as 6 GB VRAM. |
| **Type-Aware Token Budgets** | Calibrated decode boundaries: MCQ ($240\text{ tok}$), True/False ($160\text{ tok}$), Short Answer ($180\text{ tok}$). | Prevents runaway decode loops, eliminates token waste, and accelerates autoregressive generation. |
| **Multi-Tier Validation Gates** | Pydantic schema validation, MCQ distractor uniqueness checks, placeholder filtering, and domain alignment. | Rejects generic placeholders (`choice a`, `none`, empty options), malformed JSON, and hallucinations. |
| **Provenance Tracking** | Regex-extracted markers: `=== [Source: Page X \| Section: Y] ===` validated against document structure. | Pins questions to verified physical pages and sections, sanitizing unconfirmed claims to `null`. |
| **Semantic Answer Evaluation** | LLM-based semantic rubric ($1.0$, $0.5$, $0.0$) backed by a deterministic token-overlap fallback. | Awards credit for conceptually correct answers even when student phrasing differs from the answer key. |
| **Cognitive Mastery Analytics** | Topic accuracy aggregation categorizing mastery into Strong ($\ge 75\%$) vs. Weak ($<75\%$). | Provides students with actionable guidance and single-click generation of targeted remediation quizzes. |
| **Conversational Assistant** | State-managed 8-intent conversational agent (`conversational_agent.py`) with document change detection. | Enables natural dialogue: refine difficulty, expand questions, explain solutions, and query document content. |
| **ReportLab Assessment Export** | Deterministic PDF generation compiling quiz sheets, answer keys, explanations, and student scorecards. | Produces professional, printable PDF assessment documents with clean academic styling. |
| **Offline Verified Dataset Mode** | Curated 50-item academic dataset (`genquiz_dataset.csv`) with automatic type and topic top-up. | Enables immediate testing, demonstration, and evaluation without API keys or GPU loading. |
| **In-Memory LoRA Merge** | `merge_and_unload()` at load time in BF16/FP16 (`LOCAL_MERGE_LORA=0` rolls back; never for 4-bit; nothing written to disk). | Measured ~2x faster local decoding with numerically equivalent outputs (see §P). |
| **Answer Verification** | `answer_verifier.py`: advisory source checks, batched local re-check, cloud review; bounded regeneration. | Lowers the rate of wrong answer keys and labels every question's verification status honestly. |
| **Diagnostic Assessment** | `diagnostic.py` / `diagnostic_ui.py`: whole-document quiz, topics from PDF headings, topic-wise analysis dashboard. | Shows strong, developing and weak topics from the student's actual answers. |
| **Adaptive Learning** | `adaptive.py` / `adaptive_ui.py`: section-targeted practice quizzes, evidence-based difficulty, progress tracking. | Lets students practise weak topics and measure improvement against their diagnostic. |
| **Performance Instrumentation** | `perf_metrics.py`: optional per-stage timers (load, prefill/decode, retries, cloud request). | Collapsed "⏱️ Performance Breakdown" in the UI; does not change generation. |

---

## D. Technology Stack

| Technology | Where It Is Used | Why It Was Selected |
|---|---|---|
| **Python 3.10+** | Core runtime across all modules. | Universal ecosystem support for machine learning, PyTorch, and data processing. |
| **Streamlit 1.40+** | Web application UI (`app.py`). | Rapid reactive UI development with native session state management and element caching. |
| **PyTorch 2.0+** | Local model execution and tensor math. | Native support for CUDA, `torch.inference_mode()`, BF16 floating-point arithmetic, and KV caching. |
| **Hugging Face Transformers** | Model loading, chat templating, tokenization. | Standardized interface for causal language models and architecture-specific tokenizers. |
| **PEFT (v0.10+)** | Parameter-Efficient Fine-Tuning runtime. | Attaches and manages low-rank adaptation (LoRA) matrices without modifying base model weights. |
| **BitsAndBytes (v0.43+)** | Optional 4-bit (NF4) quantization. | Memory-constrained execution toggle for GPUs with less than 4 GB of VRAM. |
| **PyMuPDF (`fitz`)** | Document ingestion (`pdf_processor.py`). | 10x faster than PyPDF2/pypdf; extracts precise font sizes, bounding blocks, and clean page streams. |
| **Rank-BM25 & Custom MMR** | Context retrieval (`pdf_processor.py`). | Fast, interpretable lexical passage retrieval and diversity re-ranking without heavyweight vector DBs. |
| **Pydantic (v2.5+)** | Structured data validation (`quiz_generator.py`). | Enforces strict type contracts, field constraints, and custom validators on LLM JSON payloads. |
| **ReportLab (v4.0+)** | Assessment document export (`export_utils.py`). | Programmatic generation of publication-quality PDF worksheets, score tables, and answer keys. |
| **Groq Python SDK** | Cloud API inference (`llm_service.py`). | Ultra-low latency inference engine running on Groq LPU hardware for rapid classroom generation. |
| **OpenAI Python SDK** | Cloud alternative provider (`llm_service.py`). | Seamless compatibility for enterprise GPT-4o-mini / GPT-4o endpoints. |
| **Pandas (v2.0+)** | Dataset management (`dataset.py`). | High-performance manipulation, filtering, and stratification of assessment dataset records. |
| **Pytest (v8.0+)** | Automated regression suite (`tests/`). | Robust unit and integration testing covering batching, grounding, parser logic, and UI flows. |

---

## E. System Architecture

The following diagram illustrates the complete end-to-end dataflow across the three available generation pipelines. On top of it sits a **learning layer**: the Diagnostic Assessment and Adaptive Learning tabs call the same `QuizGenerator`, the answer verifier and `QuizEvaluator`, and keep attempt history per document fingerprint ([§K2](#k2-diagnostic-assessment-adaptive-learning--answer-verification)). The learning flow is: **PDF upload → diagnostic → topic-wise analysis → targeted practice quiz → reassessment → progress dashboard**.

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion & Retrieval Pipeline"]
        A["User Uploads PDF"] --> B["PyMuPDF Text & Heading Extraction"]
        B --> C["Section & Passage Chunking"]
        C --> D["BM25 Relevance Scoring"]
        D --> E["MMR Diversity Filtering (λ=0.65)"]
        E --> F["Prioritized Context Passages<br/>with Provenance Markers"]
    end

    subgraph PROMPT ["2. Prompt Construction & Dispatch"]
        F --> G["Prompt Parser & Requirements Analyzer<br/>(Count, Types, Difficulty, Topic)"]
        G --> H["Exemplar Retrieval (3 Few-Shot Records)"]
        H --> I{"Provider Selection"}
    end

    subgraph INFERENCE ["3. Execution Engines"]
        I -- "Local (BF16 / LoRA)" --> J["Parallel Micro-Batcher (B=4)<br/>Left-Padding + KV Cache"]
        J --> K["Qwen2.5-1.5B-Instruct + LoRA<br/>(torch.inference_mode on GPU)"]

        I -- "Cloud (Groq / OpenAI)" --> L["Cloud API Completion<br/>(openai/gpt-oss-120b or llama-3.3-70b)"]

        I -- "Offline Demo" --> M["Verified Seed Dataset Query<br/>(genquiz_dataset.csv)"]
    end

    subgraph VALIDATION ["4. Guardrails & Validation Pipeline"]
        K --> N["Output JSON Sanitizer"]
        L --> N
        M --> N
        N --> O{"Multi-Tier Validation"}
        O -- "Fails" --> P["Targeted Sequential Retry"]
        P --> N
        O -- "Passes" --> Q["Pydantic Model Assembly<br/>(GeneratedQuiz)"]
    end

    subgraph INTERACTION ["5. Assessment & Export Pipeline"]
        Q --> R["Interactive Quiz UI (Dark/Light Adaptive)"]
        R --> S["Student Submits Answers"]
        S --> T["Semantic Short-Answer Rubric + Exact Grading"]
        T --> U["Cognitive Mastery Analytics (Strong/Weak Areas)"]
        T --> V["PDF Assessment Export (ReportLab)"]
        R --> W["Conversational Assistant (8 Intents)"]
    end
```

### Architectural Pipeline Differences

1. **Local Generation Pipeline:**
   - Context is split across targeted micro-batches.
   - Micro-batches of 4 questions are tokenized with **left-padding** and passed through the base model merged with LoRA weights.
   - Operates fully air-gapped on the local GPU with **zero external network calls**.
   - If an item fails validation, the system triggers a targeted sequential retry using prompt-repaired feedback.

2. **Cloud Generation Pipeline (Groq / OpenAI):**
   - Dispatches a monolithic request with dynamic token allocation (`max_tokens = max(3500, count * 350)`).
   - Utilizes JSON Object Mode or Strict JSON Schema Mode supported natively on Groq LPUs.
   - Validates generated items against physical PDF markers and executes sequential fallback retries for missing questions.

3. **Demo Mode (Zero-Compute Fallback):**
   - Retrieves verified records from `genquiz_dataset.csv` matching requested topics and question types.
   - If a topic has fewer questions than requested, it tops up with other verified records of the identical type from the general dataset.
   - Requires neither GPU hardware nor API keys.

---

## F. Models Used

### 1. Local Base Model
- **Hugging Face Model ID:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Architecture:** Dense causal language model featuring RoPE positional embeddings, SwiGLU activation functions, RMSNorm, and Grouped Query Attention (GQA).
- **Parameters:** 1.54 Billion parameters ($1,543,714,816$ parameters).
- **Layers & Precision:** 28 Transformer layers; default precision is **Bfloat16 (BF16)**.
- **Why Selected?**
  - Fits comfortably within consumer GPU memory: consumes only **3.08 GB in BF16**, leaving over **2.7 GB of free VRAM headroom** on a 6 GB NVIDIA RTX 4050.
  - Demonstrates strong native instruction-following and JSON schema generation capabilities out of the box compared to older 1B–3B alternatives.
- **Limitations:** Limited parametric world knowledge compared to 70B+ models; strictly dependent on retrieved document passages for factual correctness.

### 2. LoRA Fine-Tuning & PEFT Architecture
- **Adapter Directory:** `fine_tuned_adapter/` (and `genquiz_lora_adapter/`)
- **Adapter Weight File:** `adapter_model.safetensors` (Size: **35.2 MB** / $36,981,856\text{ bytes}$)
- **PEFT Framework:** Hugging Face PEFT (v0.21.2)
- **LoRA Hyperparameters:**
  - **Rank ($r$):** 16
  - **Scaling Factor ($\alpha$):** 32 ($\text{scaling} = \frac{\alpha}{r} = 2.0$)
  - **Dropout:** 0.05
  - **Target Modules:** All linear projections across self-attention and feed-forward blocks:
    `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Training Setup (`GenQuiz_FineTuning.ipynb`):**
  - **Method:** QLoRA 4-bit SFT via TRL `SFTTrainer` on a free Google Colab T4 GPU (16 GB).
  - **Optimizer & Schedule:** AdamW, learning rate $2 \times 10^{-4}$, cosine learning rate decay, 10 warmup steps.
  - **Batching:** `per_device_train_batch_size = 1`, `gradient_accumulation_steps = 4` (effective batch size = 4).
  - **Epochs:** 5 epochs over `data/train_sft.jsonl`.
- **What the LoRA Adapter Teaches the Model:**
  - Strict adherence to the `SFTQuestionOutput` JSON schema (generating exact keys: `question_id`, `question`, `question_type`, `options`, `correct_answer`, `explanation`, `difficulty`, `bloom_level`).
  - Strict pedagogical distractor formulation (creating 4 mutually exclusive, plausible options without generic placeholders).
  - Accurate Bloom taxonomy alignment (Remember, Understand, Apply, Analyze).
- **What the Adapter DOES NOT Teach:**
  - The adapter does **not** inject static domain knowledge into weights. It learns the *formulation style* and relies on the user's uploaded PDF text supplied during inference for facts.
- **In-Memory Merge at Inference:** By default the adapter is merged into the BF16 base weights in memory (`merge_and_unload()`), removing per-layer LoRA overhead. A blinded evaluation found no quality difference (21/40 vs 20/40 correct keys, p = 1.00) and teacher-forced KL of 0.0007 vs. the unmerged model. Set `LOCAL_MERGE_LORA=0` to use the unmerged PEFT model; 4-bit loading is never merged.

### 3. Quantization Analysis: BF16 vs. NF4
During Phase 5 technical verification, isolated multi-process benchmarks were conducted on the **RTX 4050 Laptop GPU (6 GB)** comparing **BF16** against **4-bit NormalFloat (NF4)** using BitsAndBytes.

| Metric | Native BF16 (Production Default) | 4-bit NF4 (BitsAndBytes) | Variance / Impact |
|---|:---:|:---:|---|
| **Cold Model Loading** | **10.98 s** | 11.78 s | BF16 loads 0.8s faster |
| **Allocated VRAM (Post-Load)** | 3.01 GB | **1.17 GB** | NF4 saves 1.84 GB VRAM (-61.2%) |
| **Peak VRAM (30 Questions)** | 3.24 GB | **1.44 GB** | NF4 saves 1.80 GB VRAM (-55.6%) |
| **4 Questions Latency (Median)** | **18.70 s** | 32.20 s | BF16 is **1.72x faster** (+72.2% latency in NF4) |
| **10 Questions Latency** | **117.27 s (11.7 s/q)** | 190.85 s (19.1 s/q) | BF16 is **1.63x faster** (+62.7% latency in NF4) |
| **30 Questions Latency** | **332.34 s (11.1 s/q)** | 438.10 s (14.6 s/q) | BF16 is **1.32x faster** (+31.8% latency in NF4) |
| **Throughput Range** | **8.9 – 15.6 tokens/sec** | 4.7 – 8.5 tokens/sec | BF16 provides higher decode speed |
| **Validation Pass Rate** | **100% (4Q), 100% (10Q)** | **100% (4Q), 100% (10Q)** | Identical output quality & schema validity |

> [!IMPORTANT]
> **Engineering Decision:** **BF16 is maintained as the production standard.** On consumer Ada Lovelace GPUs, NF4 introduces runtime dequantization overhead: each 4-bit weight must be unpacked into 16-bit registers on every forward pass. Because the 1.5B model occupies only 3.08 GB in BF16, the 192 GB/s memory bus streams weights instantly, making native BF16 arithmetic **1.32x to 1.72x faster**. NF4 is preserved strictly as an optional fallback (`LOCAL_LOAD_IN_4BIT=true`) for sub-4 GB GPUs.

### 4. Cloud LLM Architecture (Groq & OpenAI)
- **Groq Integration:**
  - Default Model: `llama-3.3-70b-versatile` or `openai/gpt-oss-120b` (configured in `.env`).
  - Architecture: Cloud inference executing on Groq Language Processing Units (LPUs).
  - **Does Groq use our LoRA adapter?** **No.** Groq runs base foundation models in the cloud. The local LoRA adapter is used solely for local GPU inference.
  - Output Guarantee: Uses `response_format={"type": "json_object"}` or Strict JSON Schema Mode (`type: "json_schema"`), with token ceilings dynamically scaled up to 16,384 tokens.
- **OpenAI Integration:**
  - Supported Models: `gpt-4o-mini`, `gpt-4o`, `gpt-3.5-turbo`.
  - Used for cloud generation and semantic short-answer rubric evaluations.

### 5. Comparative Model Matrix

| Aspect | Local Model (Qwen2.5-1.5B + LoRA) | Cloud Model (Groq API) |
|---|---|---|
| **Execution Environment** | Local GPU (NVIDIA RTX 4050 6GB) | Groq LPU Datacenter Cloud |
| **Model Weights** | `Qwen2.5-1.5B-Instruct` | `llama-3.3-70b-versatile` / `openai/gpt-oss-120b` |
| **LoRA Adapter Applied?** | **Yes** (`fine_tuned_adapter/`, 35.2 MB) | **No** (Foundation weights + in-context exemplars) |
| **Internet Requirement** | **Zero (100% Offline)** | Required (Active outbound HTTPS connection) |
| **API Cost / Key** | Free, zero API credentials required | Free tier available; requires `GROQ_API_KEY` |
| **Generation Latency** | ~3.65s – 11.0s per question (Batch $B=4$) | ~0.8s – 1.8s per question |
| **Privacy Guarantee** | Complete (Document never leaves local RAM) | Passages transmitted securely via TLS to Groq API |
| **Supported Batch Size** | Micro-batches of 4 items | Monolithic single-prompt multi-question payload |
| **Best Used For** | Confidential exams, offline labs, zero API cost | Rapid generation of 10–30 questions in seconds |

---

## G. Dataset Engineering & SFT Corpus

### Overview of `genquiz_dataset.csv`
The project maintains a verified educational seed dataset at `genquiz_dataset.csv` containing **50 standardized assessment records** across Generative AI and deep learning topics.

### Dataset Schema (16 Standardized Columns)
1. `question_id`: Unique identifier (e.g., `GAI001` to `GAI050`).
2. `subject`: Academic discipline (`Generative AI`).
3. `topic`: 17 core curriculum topics (e.g., *Transformer architecture*, *Self-attention*, *RAG*, *Prompt engineering*, *LoRA*).
4. `subtopic`: Granular concept focus (e.g., *Generative vs discriminative models*, *Key-Value caching*).
5. `context`: Authoritative source context snippet representing course reading material.
6. `question`: Formulation of the assessment prompt.
7. `question_type`: Question modality (`MCQ`, `True/False`, `Short Answer`, `Fill in the Blank`).
8. `option_a`: Option A string (for MCQs).
9. `option_b`: Option B string (for MCQs).
10. `option_c`: Option C string (for MCQs).
11. `option_d`: Option D string (for MCQs).
12. `correct_answer`: Deterministic answer string or letter key.
13. `explanation`: Pedagogical explanation describing why the answer is correct.
14. `difficulty`: Cognitive challenge level (`Easy`, `Medium`, `Hard`).
15. `bloom_level`: Bloom's taxonomy tier (`Remember`, `Understand`, `Apply`, `Analyze`).
16. `source`: Provenance citation (`AI-assisted educational content; verified`).

### Question Type Breakdown
- **Multiple Choice Questions (MCQ):** 25 records (50.0%)
- **Short Answer:** 10 records (20.0%)
- **True/False:** 8 records (16.0%)
- **Fill in the Blank:** 7 records (14.0%)

### SFT Data Preparation (`prepare_dataset.py`)
`prepare_dataset.py` validates the CSV against Pydantic models and generates a **stratified 80/20 train/validation split**:
- `data/train_sft.jsonl`: **40 examples** (20 MCQ, 8 Short Answer, 6 True/False, 6 Fill in the Blank).
- `data/val_sft.jsonl`: **10 examples** (5 MCQ, 2 Short Answer, 2 True/False, 1 Fill in the Blank).

### Two Distinct Data Sources Explained
To avoid any confusion during demonstrations:
1. **The 50-Item Seed Dataset (`genquiz_dataset.csv`):** Used during LoRA fine-tuning to teach the model structured formatting, and used in live generation as 3 in-context few-shot style exemplars.
2. **The User-Uploaded PDF:** The **sole factual source of truth** for quiz generation. The model is constrained to formulate questions exclusively from retrieved PDF passages.

---

## H. PDF Processing & Retrieval Pipeline

```
[Raw PDF File]
       │
       ▼
[PyMuPDF Page Stream] ───► Filter repetitive running headers & footers
       │
       ▼
[Font Size Histogram] ───► Detect headings & structural sections
       │
       ▼
[Passage Segmenter] ────► Segment into 500–1200 char semantic passages
       │
       ▼
[BM25 Okapi Scorer] ────► Rank passages matching topic keywords
       │
       ▼
[MMR Diversity Reranker] ─► Select diverse passages across pages (λ=0.65)
       │
       ▼
[Context Assembly] ─────► Embed source markers: === [Source: Page X | Section: Y] ===
```

### 1. PyMuPDF Layout Extraction
`extract_text_from_pdf` in `pdf_processor.py` ingests the PDF byte stream:
- Determines document readability. If an uploaded document has fewer than 50 characters, it flags the document as scanned/unreadable.
- Analyzes span font sizes to identify section headers (spans with font sizes significantly larger than the page median).
- Strips recurring header and footer strings (page numbers, book titles).

### 2. Okapi BM25 Ranking with Heading Bonuses
Passages are scored using BM25:
$$\text{Score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- If a query keyword appears inside a detected passage heading, a **$1.8\times$ relevance multiplier** is awarded to prioritize primary topic sections.

### 3. Maximal Marginal Relevance (MMR)
To avoid selecting three passages from the same introductory paragraph, MMR balances relevance with diversity:
$$\text{MMR} = \arg\max_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}_1(D_i, Q) - (1 - \lambda) \cdot \max_{D_j \in S} \text{Sim}_2(D_i, D_j) \right]$$
- $\lambda = 0.65$: Ensures 65% weight on topic relevance and 35% penalty on lexical similarity to previously selected passages.

### 3b. Section-Level Passages
PyMuPDF often returns a page without blank lines, so numbered headings appearing mid-page (e.g. `4. Positional Encoding`) now start a new passage (`split_blocks_at_numbered_headings`). On the sample PDF this yields one passage per section (5 instead of 2), each with its real page and section, and the local generator assigns distinct passages to questions before reusing any. In a blinded comparison this segmentation scored 21/40 vs 16/40 correct keys (not statistically significant; p = 0.37).

### 4. Retrieval Limitations
- **No Optical Character Recognition (OCR):** Scanned image-only PDFs without an embedded text layer cannot be read.
- **Lexical Matching:** BM25 matches lexical terms rather than dense embedding vectors; queries must share vocabulary with the document.
- **Context Ceiling:** Documents are bounded to 15,000 characters to prevent prompt blowouts on local model context windows.

---

## I. Question Generation, Schema Validation & Reliability

### 1. Prompt Parser & Requirements Extraction (`parse_user_prompt`)
The natural language input parser extracts:
- Total question count ($1 \le N \le 50$, default 5).
- Difficulty level (`Easy`, `Medium`, `Hard`) using word-boundary regular expressions to prevent substring collisions (e.g., *"medium difficulty"* matches Medium, not Hard).
- Question types (`MCQ`, `True/False`, `Short Answer`) and explicit counts (e.g., *"3 MCQs and 2 short answer"*).
- Topic focus and pedagogical emphasis.

### 2. Parallel Micro-Batching on Local GPU ($B=4$)
Rather than generating questions sequentially one-by-one:
- The question queue is partitioned into chunks of 4 (`PARALLEL_MICRO_BATCH_SIZE = 4`).
- Prompts are tokenized with **left-padding** (`tokenizer.padding_side = "left"`).
- Causal generation executes inside `torch.inference_mode()` with `use_cache=True`.
- Model output decode stops immediately upon emitting the Qwen `<|im_end|>` token (`ID: 151645`).

### 3. Multi-Tier Validation Guardrails
Every candidate question must pass eight sequential validation gates:
1. **JSON Syntax:** Strips markdown backticks and extracts outer JSON braces.
2. **Schema Validity:** Pydantic model `GeneratedQuestion` validates all expected fields.
3. **MCQ Keys:** Verifies options dictionary has exactly keys `A`, `B`, `C`, and `D`.
4. **Placeholder Filter:** Rejects generic options (`option a`, `none`, `...`) while allowing single-character technical variables (`"V"`, `"K"`, `"1"`).
5. **Distractor Distinctness:** Ensures all 4 options are distinct strings.
6. **Answer Key Resolution:** Normalizes answer prefixes (`"Option A"`, `"A)"`, `"A."`) to a single letter in `['A', 'B', 'C', 'D']`.
7. **Question-Answer Alignment:** Prevents cross-domain contradictions and ensures Short Answer solutions exhibit conceptual overlap with source passages.
8. **Provenance Attribution:** Verifies model-reported `source_page` and `source_section` against actual markers in the prompt. Unverified citations are sanitized to `null`.

### 4. Sequential Retry & Partial Delivery
- If an item in a micro-batch fails validation, it routes to `generate_single_question_local()` for a targeted repair attempt.
- If unrecoverable errors occur on individual questions, the pipeline delivers all valid questions as long as $\ge 50\%$ succeed, renumbering them sequentially (`Q1, Q2, ...`) and providing a transparent UI notice.

---

## J. Conversational Quiz Assistant (8 Intent Architecture)

The assistant (`conversational_agent.py`) processes user messages through an intent classifier supporting eight distinct conversational intents:

| Intent Category | Trigger Examples | Assistant Action |
|---|---|---|
| **1. `CREATE_QUIZ`** | *"Create 10 MCQs from this document"*, *"Generate a hard quiz on Attention"* | Re-parses parameters, retrieves fresh passages, and formulates a new quiz. |
| **2. `ADD_QUESTIONS`** | *"Add 3 more MCQs"*, *"Generate 5 additional questions"* | Preserves existing questions and appends new, deduplicated items. |
| **3. `CHANGE_DIFFICULTY`** | *"Make the questions harder"*, *"Switch difficulty to Easy"* | Reformulates questions at the target difficulty while preserving topic and types. |
| **4. `CHANGE_TYPES`** | *"Convert questions into True/False"*, *"Give me only MCQs"* | Converts the active quiz into the requested question modalities. |
| **5. `FOCUS_TOPIC`** | *"Focus only on Multi-Head Attention"*, *"Cover Chapter 2"* | Re-runs passage prioritization targeting the specified section. |
| **6. `EXPLAIN_ANSWER`** | *"Explain why Question 2 is correct"*, *"Why is option C right?"* | Retrieves question metadata and provides a detailed step-by-step rationale. |
| **7. `DOCUMENT_QA`** | *"What does this paper say about positional encoding?"* | Executes direct question-answering grounded in the uploaded document. |
| **8. `AMBIGUOUS`** | *"Help"*, *"What can you do?"* | Provides a friendly guide listing supported conversational commands. |

### Document Replacement Isolation
If the user uploads a new PDF during an active chat session, `handle_document_change` detects the hash mismatch, resets the question history, and notifies the user to prevent cross-document hallucinations.

---

## K. Quiz Evaluation & Cognitive Mastery Tracking

### 1. Deterministic Grading
- **MCQ Questions:** Evaluated by strict letter comparison (`user_ans.upper() == correct_ans.upper()`).
- **True/False Questions:** Normalized to boolean strings (`"True"` vs `"False"`).

### 2. Semantic Short-Answer Rubric
Short-answer submissions are evaluated using a 3-tier semantic rubric:
- **Full Credit ($1.0\text{ pt}$):** Student conveys the core mechanism or concept, regardless of differing wording or synonyms.
- **Partial Credit ($0.5\text{ pt}$):** Student demonstrates partial understanding but omits a crucial distinction.
- **No Credit ($0.0\text{ pt}$):** Student response is factually incorrect, missing, or irrelevant.

### 3. Deterministic Heuristic Fallback
If cloud LLM evaluation is unavailable, `SemanticShortAnswerEvaluator` falls back to content-token overlap:
- Normalizes punctuation and filters out 100+ standard English stopwords.
- Compares student content tokens against the expected answer:
  - $\ge 60\%$ token overlap $\rightarrow$ Full Credit ($1.0$).
  - $30\% - 59\%$ token overlap $\rightarrow$ Partial Credit ($0.5$).
  - $< 30\%$ token overlap $\rightarrow$ No Credit ($0.0$).

### 4. Cognitive Mastery Diagnostics
Topics are aggregated and scored:
- **Strong Areas ($\ge 75\%$ accuracy):** Highlighted with positive reinforcement.
- **Weak Areas ($< 75\%$ accuracy):** Flagged with adaptive recommendations and a single-click button to *"Generate Targeted Quiz on Weak Topics"*.

> When the local model is the active provider, short answers are graded by the labelled rule-based fallback: the local adapter is trained to write questions, not to grade free text. Cloud providers still use the semantic rubric.

---

## K2. Diagnostic Assessment, Adaptive Learning & Answer Verification

### Diagnostic Assessment (🩺 tab)
1. Use the PDF from the Quiz Generator tab or upload another; choose question count (default 10), difficulty and types.
2. A whole-document quiz is generated by the existing pipeline (no topic phrase, so MMR spreads questions across sections).
3. **Topics come only from the PDF:** section headings detected by the segmenter, or one topic per page when a PDF has no headings.
4. **Question → topic mapping** uses, in order: verified section metadata, the evidence quote, page metadata (only when that page holds one topic), then content overlap. Each question records its mapping basis; anything else is reported as *Unmapped*, never guessed.
5. Results: score, colour-coded topic chart, Strong (≥75%) / Developing (50–74%) / Weak (<50%) topics, *tentative* when a topic had fewer than 2 questions, untested topics as *not assessed*, concepts to revise, question review with explanation and source, and a recommended next step.

### Adaptive Learning (📈 tab)
- **Topic ranking:** latest evidence per topic, pooling newest attempts until ≥2 answered questions; Weak first, then Developing. Strong topics are never recommended.
- **Targeted quiz:** the generator receives a sub-document containing only the selected sections' passages (real pages and headings), so all questions come from those sections. If a section is too short, the request is capped (~1 question per 120 characters) or refused with an explanation.
- **Difficulty:** pooled recent accuracy <50% → Easy, 50–74% → Medium, ≥75% → Hard. Fewer than 2 answered questions → Medium by default (no decision from one question). The student can override it.
- **No repeats:** earlier questions on the same document are passed to the generator's existing duplicate checks (`exclude_questions`), with a final filter as a safety net.
- **Progress:** per topic, first diagnostic vs. latest result: Improved (≥ +20 pp), Improving (+5–19), Declined (≤ −5), Strong, No change, or Not assessed; plus learning history.
- **Persistence:** Streamlit session state, keyed by a document fingerprint (filename, counts and a full-text hash), so different PDFs never mix. **History is lost when the browser session resets or the app restarts.**

### Answer Verification (calibrated, honest)
Calibrated on blind-graded questions:
- **Lexical source checks are advisory.** They rejected 27–60% of correct keys, so they set a status but never reject.
- **The local self-check re-solves each question from its passage in two option orders.** It caught ~26–45% of wrong keys with ~0–7% false rejections, and it is the only local rejection rule. Rejected questions are regenerated within the existing retry limit.
- **Cloud generation adds one batched review call** to the same provider, plus at most one top-up call for rejected questions.
- **Per-question badges say "re-checked", never "verified correct".** An evidence-quoting prompt was tested and reverted for the local model because it lowered blind-graded accuracy.

---

## L. Project Folder Structure

```
D:\GenQuiz\
├── app.py                                  # Primary Streamlit application entry point
├── adaptive.py                             # Adaptive learning logic: topic ranking, difficulty, progress
├── adaptive_ui.py                          # 📈 Adaptive Learning tab
├── answer_verifier.py                      # Calibrated answer-key verification and status labels
├── conversational_agent.py                 # 8-intent conversational quiz assistant
├── diagnostic.py                           # Diagnostic assessment: topics, mapping, analysis, store
├── diagnostic_ui.py                        # 🩺 Diagnostic Assessment tab (shared answer/results views)
├── perf_metrics.py                         # Optional per-stage performance instrumentation
├── ui_messages.py                          # Shared user-facing error and AI-limitation wording
├── dataset.py                              # DatasetManager for CSV exemplar retrieval
├── DATASET_METHODOLOGY.md                  # Comprehensive dataset methodology guide
├── export_utils.py                         # ReportLab PDF assessment exporter
├── genquiz_dataset.csv                     # 50-item standardized educational seed dataset
├── GenQuiz_FineTuning.ipynb                # QLoRA fine-tuning notebook for Google Colab
├── llm_service.py                          # Provider-agnostic LLM interface (Local, Groq, OpenAI)
├── local_model_service.py                  # PyTorch BF16 parallel micro-batching inference engine
├── pdf_processor.py                        # PyMuPDF text extraction, BM25 ranking, and MMR diversity
├── prepare_dataset.py                      # SFT JSONL dataset validator and 80/20 train/val splitter
├── quiz_evaluator.py                       # Scoring engine, semantic short-answer rubric, and mastery
├── quiz_generator.py                       # Prompt parsing, Pydantic models, and validation guardrails
├── requirements.txt                        # Python dependencies
├── .env.example                            # Example environment variable configuration
├── data/
│   ├── train_sft.jsonl                     # 40-record SFT training dataset
│   └── val_sft.jsonl                       # 10-record SFT validation dataset
├── fine_tuned_adapter/                     # Production LoRA adapter directory
│   ├── adapter_config.json                 # LoRA configuration (r=16, alpha=32, target modules)
│   ├── adapter_model.safetensors           # LoRA trained weights (35.2 MB)
│   ├── chat_template.jinja                 # Qwen chat template definition
│   └── tokenizer.json                      # Fast BPE tokenizer definition
├── sample_documents/
│   └── attention_and_transformers.pdf      # Sample textbook PDF for testing & benchmarking
└── tests/
    ├── test_adaptive.py                    # Adaptive learning: selection, targeting, difficulty, progress, UI
    ├── test_answer_verification.py         # Verification policy, self-check, cloud review, segmentation
    ├── test_conversational_quiz.py         # Tests for conversational assistant intents
    ├── test_diagnostic.py                  # Diagnostic: topics, mapping, scoring, store, UI
    ├── test_integration_polish.py          # Error wording, local short-answer grading, result notices
    ├── test_lora_merge.py                  # In-memory merge, rollback switch, 4-bit, device detection
    ├── test_perf_metrics.py                # Instrumentation does not alter generation settings
    ├── test_dataset.py                     # Tests for dataset loading and validation
    ├── test_fast_inference.py              # Tests for parallel micro-batching and latency
    ├── test_grounding_and_alignment.py     # Tests for PDF grounding and distractor alignment
    ├── test_intelligent_pdf_selection.py   # Tests for BM25 and MMR passage retrieval
    ├── test_local_batching.py              # Tests for batched tensor shapes and left-padding
    ├── test_local_model.py                 # Tests for LoRA adapter loading and generation
    ├── test_pdf_processor.py               # Tests for PyMuPDF text and heading extraction
    ├── test_quiz_evaluator.py              # Tests for scoring and semantic short-answer grading
    ├── test_sft_dataset.py                 # Tests for SFT JSONL formatting
    └── test_ui_grounding_visibility.py     # Tests for UI contrast and citation rendering
```

---

## M. Hardware & Software Requirements

### Hardware Requirements
- **Tested Development System:** Intel Core i5-13450HX, 24 GB DDR5 RAM, Windows 11 Home 64-bit.
- **Local GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM, Ada Lovelace).
- **Minimum for Local Inference (BF16):** NVIDIA GPU with $\ge 6\text{ GB}$ VRAM, CUDA Compute Capability $\ge 7.0$.
- **Minimum for Local Inference (4-bit NF4):** NVIDIA GPU with $\ge 4\text{ GB}$ VRAM (via `LOCAL_LOAD_IN_4BIT=true`).
- **Cloud / Demo Mode:** Any standard CPU (Intel/AMD), 4 GB RAM, no GPU required.
- **Disk Storage:** ~4.5 GB free disk space (Base model weights ~3.1 GB, LoRA adapter ~35 MB, Python environment ~1.4 GB).

### Software Environment
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS (Cloud/Demo mode only).
- **Python Version:** Python 3.10 to 3.12 (Tested on Python 3.12.3).
- **CUDA Toolkit:** CUDA 12.1 – 12.6 supported.

---

## N. Installation & Setup Guide

### 1. Clone the Repository
```powershell
git clone https://github.com/your-username/GenQuiz.git
cd GenQuiz
```

### 2. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> [!TIP]
> If installing PyTorch with CUDA support on Windows, ensure the CUDA wheel is installed:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Open `.env` and add your Groq API key (optional if using Local Model or Demo Mode):
```ini
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
LLM_PROVIDER=groq
```

Optional settings (defaults shown):

| Variable | Default | Effect |
|---|---|---|
| `LOCAL_MERGE_LORA` | `1` | Merge the LoRA adapter in memory at load (BF16/FP16). `0` = unmerged rollback. |
| `LOCAL_LOAD_IN_4BIT` | `0` | 4-bit NF4 loading for GPUs with <4 GB VRAM (slower; never merged). |
| `QUIZ_VERIFICATION` | `1` | `0` disables answer-key verification. |
| `QUIZ_VERIFIER` | `auto` | `auto` (local self-check / same-provider cloud review), `local`, `cloud` (opt-in: sends passages to the cloud for local quizzes), `off`. |
| `LOCAL_MIN_SUCCESS_RATIO` | `0.5` | Minimum share of requested questions for partial delivery. |

### 5. Launch the Streamlit Web Application
```powershell
streamlit run app.py --server.port 8502
```
Open [http://localhost:8502](http://localhost:8502) in your browser.

---

## O. Step-by-Step User Guide

1. **Select Provider:** In the left sidebar under *Target LLM Provider*, choose **Fine-Tuned Local Model (QLoRA / PEFT)** for local offline generation, **Groq** for high-speed cloud generation, or **Demo Mode** for instant testing using the verified dataset.
2. **Upload PDF:** In the main section under *1. Document Ingestion*, click *Browse files* and upload your PDF (or use `sample_documents/attention_and_transformers.pdf`).
3. **Verify Extraction:** Review the detected page count, character count, and text preview.
4. **Choose Mode:** Under *2. Assessment Instructions*, select **Live Generation** or **Demo Mode**.
5. **Enter Prompt:** Type your instructions in natural language, for example:
   > *"Generate 5 questions about Attention Mechanisms at Medium difficulty. Include 3 MCQs and 2 short-answer questions."*
6. **Generate Quiz:** Click **🚀 Generate Quiz**. Monitor real-time micro-batch progress.
7. **Inspect Provenance:** In the Quiz Player, expand *📍 Document Grounding & Coverage Summary* to see verified source pages and section citations.
8. **Attempt the Quiz:** Answer the questions in the interactive form.
9. **Submit & Evaluate:** Click **✅ Submit Answers & Evaluate**. View earned score, percentage, passing status, and cognitive mastery diagnostics.
10. **Export Report:** Click **📥 Download Assessment Report (PDF)** to download a formatted PDF evaluation sheet.
11. **Chat with Assistant:** Switch to the *💬 Conversational Assistant* tab to ask for answer explanations, request harder questions, or ask questions about the PDF text.
12. **Diagnostic Assessment:** Open *🩺 Diagnostic Assessment*, keep the uploaded PDF, choose 10 questions, click **🩺 Start Diagnostic Assessment**, answer, and submit to see topic-wise strengths and weaknesses.
13. **Adaptive Learning:** Open *📈 Adaptive Learning*, accept the recommended weak topic and difficulty, click **🎯 Generate Adaptive Quiz**, submit, and review the topic-by-topic progress table and learning history.

---

## P. Empirical Performance Benchmarks

### Measured in the final GenQuiz 2.0 integration (RTX 4050 Laptop, 6 GB; sample PDF; BF16)

These numbers come from instrumented runs in this phase (`perf_metrics`), using the sample 2-page PDF. Expect different values on larger documents.

| Measurement | Result |
|---|---|
| Decode time per step, unmerged LoRA (input-device bug present) | 67.8–71.3 ms |
| …after `_model_input_device()` fix, unmerged | 50.4–51.3 ms |
| …after fix + in-memory LoRA merge (current default) | 26.6–28.4 ms |
| Warm 5-MCQ quiz (merged, after the model is loaded) | 9.9–18.7 s (retries cause the spread) |
| Peak VRAM allocated during generation | 3,335 MB unmerged → 3,145 MB merged |
| First standard quiz in a fresh process (model load included), 5 questions via the UI | 60.0 s |
| Diagnostic, 10 questions via the UI (first generation in process) | 37.3–46.9 s |
| Adaptive practice quiz, 2 questions (section-capped) via the UI | 5.7–15.7 s |
| Conversational turns (create / harder / add 2 / focus / explain) | 11.7 / 6.9 / 7.9 / 20.5 / 0.2 s |

Blinded answer-key accuracy (local model, sample PDF, one grader, pre-registered rubric): merged 21/40 vs unmerged 20/40 (p = 1.00). In a 2×2 test, old prompt + section passages scored 13/20. Answer keys remain the main quality limitation.

### Earlier measurements (reported in previous sessions, not re-measured)

The tables below come from earlier reports (`GENQUIZ_2.0_*.md`, `GENQUIZ_GROQ_VALIDATION_AUDIT.md`), produced before the LoRA merge and device fix.

### Local Generation: Baseline vs. Optimized Batched Inference

| Workload | Sequential Baseline ($B=1$) | Parallel Batched ($B=4$) | Speedup Factor | Latency Reduction | Peak VRAM | Validated Rate |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **4 Questions** | 33.63 s (8.41 s/q) | **14.61 s (3.65 s/q)** | **2.30x faster** | **-56.6%** | 3.27 GB | 4 / 4 (100%) |
| **10 Questions** | 139.23 s (13.92 s/q) | **77.54 s (7.75 s/q)** | **1.80x faster** | **-44.3%** | 3.27 GB | 10 / 10 (100%) |
| **30 Questions** | 547.78 s (18.26 s/q) | **349.07 s (11.64 s/q)** | **1.57x faster** | **-36.3%** | 3.27 GB | 30 / 30 (100%) |

### Groq Cloud Benchmarks (`openai/gpt-oss-120b`)

| Workload | Completion Tokens | Total Generation Time | Average Time / Question | Delivered Questions | HTTP Status |
|---|:---:|:---:|:---:|:---:|:---:|
| **5 Questions** | 1,392 tok | **3.32 s** | **0.66 s/q** | 5 / 5 (100%) | 200 OK |
| **10 Questions** | 2,907 tok | **17.69 s** | **1.77 s/q** | 10 / 10 (100%) | 200 OK |
| **20 Questions** | 4,004 tok | **30.17 s** | **1.51 s/q** | 20 / 20 (100%) | 200 OK |

---

## Q. Testing and Reliability

GenQuiz 2.0 incorporates a comprehensive automated regression suite executed via `pytest`.

```powershell
pytest tests -v
```

### Verified Test Suite Status: **356 Passed, 0 Failed** (17 test modules)

```
356 passed, 36 warnings in 16.80s
```

The warnings come from Streamlit's internal chart code (a pandas deprecation), not from GenQuiz. All model calls in the automated suite are **mocked**; real local-model behaviour was checked separately with end-to-end smoke tests through the Streamlit UI (standard quiz, conversational assistant, diagnostic, adaptive learning). The cloud paths (Groq/OpenAI structured output, review call, top-up, auth and rate-limit errors) are covered by **mocked tests only**.

### Test Coverage Highlights
- **`test_local_batching.py`:** Verifies left-padding tensor shapes, micro-batch chunking, and type-calibrated token budgets.
- **`test_grounding_and_alignment.py`:** Verifies distractor uniqueness, rejection of placeholder options, and domain mismatch detection.
- **`test_conversational_quiz.py`:** Tests classification and state handling across all 8 conversational intents.
- **`test_quiz_evaluator.py`:** Validates deterministic MCQ grading and semantic short-answer scoring rubrics.
- **Streamlit AppTest:** Automated headless interaction verifying element tree rendering, button clicks, and zero runtime exceptions.

---

## R. Limitations and Future Scope

### Existing Limitations
1. **No Scanned PDF OCR:** Ingestion relies on embedded text streams extracted via PyMuPDF; scanned image-only PDFs without an OCR layer produce empty text.
2. **Lexical Rather than Dense Retrieval:** Passage ranking uses Okapi BM25 and MMR; technical synonyms not present in the document require exact or near-exact vocabulary matches.
3. **Context Length Constraint:** PDF inputs are bounded to 15,000 characters to prevent context overflow on consumer GPUs.
4. **Heuristic Fallback for Short Answers:** When offline or using the local model, short-answer grading relies on content-token overlap heuristics, which may not capture complex multi-clause reasoning.
5. **Answer-Key Accuracy (most important):** In blinded evaluations about 50–65% of the local model's MCQ answer keys were judged correct against the source. Verification lowers but does not eliminate wrong keys; the UI labels this. Use a cloud provider when accuracy matters most.
6. **Session-Only Learning History:** Diagnostic and adaptive history is kept in Streamlit session state and is lost on a browser session reset or app restart.
7. **Small Sections Give Small Practice Quizzes:** Adaptive quizzes are capped to what a section's text can support (~1 question per 120 characters).
8. **Cloud Paths Mock-Tested:** Groq/OpenAI generation, review and top-up are verified with mocked tests; live API behaviour was not re-measured in the final phase.

### Future Scope & Planned Enhancements
- [ ] Integration of lightweight on-device OCR (e.g., Tesseract or Surya OCR) for scanned handouts.
- [ ] Dense semantic retrieval using embedded bi-encoders (e.g., `BAAI/bge-small-en-v1.5`).
- [ ] Direct export to Learning Management System formats (QTI XML, Moodle XML, Canvas Quiz format).
- [ ] Multi-document cross-comparison allowing quizzes to be synthesized across multiple lecture PDFs simultaneously.

---

## S. Security, Secrets & Privacy Architecture

- **Zero Hardcoded Credentials:** No API keys, passwords, or tokens are committed to source control. The repository maintains a strict `.gitignore` covering `.env`, virtual environments, checkpoints, and bytecode.
- **Masked Key Representation:** In the Streamlit UI, active API keys are masked using `mask_secret()` (displaying only `••••••••` or first 4 and last 3 characters), ensuring zero screen-capture exposure.
- **Local Air-Gapped Privacy:** When using the Fine-Tuned Local Model or Demo Mode, **zero data is transmitted across the network**. All document text and generated answers remain strictly in local RAM and GPU VRAM.
- **Cloud Transmission Safeguards:** When using Groq or OpenAI, only the extracted document passages relevant to the query are transmitted over TLS-encrypted HTTPS connections.

---

## T. Conclusion

GenQuiz 2.0 demonstrates that high-quality, document-grounded educational assessment does not require massive datacenter infrastructure. By coupling parameter-efficient fine-tuning (LoRA) on a compact 1.5B open-source model with lexical BM25 retrieval, MMR passage diversity, and parallel micro-batched GPU inference, the system achieves commercial-grade question formulation locally on a standard 6 GB laptop GPU while offering high-throughput cloud acceleration when needed.

---

## U. Viva Preparation Appendix (20 Technical Q&A)

Here are 20 likely viva questions with technically precise answers:

### 1. What is GenQuiz 2.0?
GenQuiz 2.0 is an academic Generative AI assessment platform that automatically extracts text from syllabus PDFs, retrieves relevant sections via BM25 and MMR, and synthesizes grounded quizzes using either a fine-tuned local LLM (Qwen2.5-1.5B + LoRA) or cloud models (Groq/OpenAI), complete with automated semantic evaluation.

### 2. Why did you choose Qwen2.5-1.5B-Instruct as your local base model?
It offers state-of-the-art instruction following and structured JSON generation at a compact parameter size (1.54B). In BF16 precision, it consumes only 3.08 GB of VRAM, fitting easily within a 6 GB consumer GPU while leaving over 2.7 GB of headroom for batched inference and KV caching.

### 3. What is LoRA, and how does it work mathematically?
Low-Rank Adaptation (LoRA) freezes the pre-trained model weights $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable rank decomposition matrices:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and rank $r \ll \min(d, k)$. For $r=16$, this trains only 18.4M parameters (1.2% of weights), saving GPU memory and preventing catastrophic forgetting.

### 4. What is the difference between PEFT and full fine-tuning?
Full fine-tuning updates all 1.54 billion parameters, requiring massive VRAM for optimizer states and gradients (~16–24 GB). PEFT (Parameter-Efficient Fine-Tuning) updates only small adapter matrices (~35 MB), allowing training on a free T4 GPU and inference on a 6 GB laptop GPU.

### 5. Why did you use BF16 instead of NF4 quantization as your default?
Our empirical benchmarks on the RTX 4050 proved that native BF16 is **1.32x to 1.72x faster** than 4-bit NF4. Because a 1.5B model is already small, the high memory bandwidth (192 GB/s) streams weights quickly. In NF4, the on-the-fly dequantization (unpacking 4-bit weights into 16-bit registers on every forward pass) creates compute overhead that slows down token decoding.

### 6. Does Groq use your local LoRA adapter?
No. Groq runs foundation models in the cloud on custom LPU (Language Processing Unit) hardware. The LoRA adapter is deployed exclusively on our local PyTorch engine. In Groq mode, we provide style and formatting constraints via 3 few-shot exemplars retrieved from our dataset.

### 7. What is BM25, and why is it preferred over vector databases here?
Okapi BM25 is a probabilistic term-matching retrieval algorithm that scores document relevance based on term frequency and inverted document frequency with document length normalization. It was chosen because it is deterministic, requires zero embedding compute or external vector database processes, and runs in milliseconds on CPU.

### 8. What is Maximal Marginal Relevance (MMR)?
MMR is a diversity re-ranking algorithm:
$$\text{MMR} = \arg\max_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}_1(D_i, Q) - (1 - \lambda) \cdot \max_{D_j \in S} \text{Sim}_2(D_i, D_j) \right]$$
We set $\lambda=0.65$ to balance topic relevance against a penalty for lexical overlap with already-selected passages, ensuring the quiz covers multiple distinct sections of the PDF.

### 9. Why is source grounding needed, and does it guarantee factual correctness?
Source grounding ensures questions are derived exclusively from the uploaded document rather than pre-trained parametric memory. However, grounding indicates *source reference alignment*, not mathematical proof of truth; if the uploaded textbook contains an error, the generated quiz will reflect that text.

### 10. How does your PDF processing handle document structure?
PyMuPDF analyzes text span blocks and font sizes. By constructing a font size histogram, headings are detected when span font sizes exceed the page median. Recurring header and footer strings are filtered to avoid contaminating passage context.

### 11. What is the role of `genquiz_dataset.csv`?
It serves two functions: (1) It provides the 50 verified training and validation examples for Supervised Fine-Tuning (SFT) in `GenQuiz_FineTuning.ipynb`, and (2) It acts as an offline verified question bank in Demo Mode when no GPU or API key is available.

### 12. How do you validate generated MCQs to ensure they are high quality?
We enforce: (a) exactly 4 options labeled A, B, C, D, (b) rejection of generic placeholders like "Option A" or "None", (c) distinctness check ensuring all 4 options are unique strings, and (d) deterministic answer mapping ensuring the correct answer resolves to a valid option key.

### 13. How does parallel micro-batching ($B=4$) improve local inference speed?
By grouping 4 questions into a single left-padded tensor forward pass inside `torch.inference_mode()`, the GPU tensor cores execute matrix multiplication for 4 prompts simultaneously. This increased throughput from 8.41 s/question to 3.65 s/question (2.30x speedup) on 4-question workloads.

### 14. What are type-aware token budgets?
Autoregressive generation latency scales directly with output length. Instead of a blanket limit of 512 tokens, we calibrate limits by question type: True/False needs only 160 tokens, Short Answer needs 180 tokens, and MCQs need 240 tokens. This stops decoding early and eliminates wasted computation.

### 15. How does the Conversational Assistant classify user intent?
It uses rule-based semantic regex matching across 8 intent classes (`create_quiz`, `add_questions`, `change_difficulty`, `change_types`, `focus_topic`, `explain_answer`, `document_qa`, `ambiguous`). This deterministic classifier executes in sub-millisecond time without incurring LLM token costs.

### 16. How are student short answers evaluated?
Through a 3-tier semantic rubric: 1.0 (Full Credit for conceptual equivalence), 0.5 (Partial Credit for incomplete answers), and 0.0 (No Credit for errors). If the LLM evaluator is offline, an automated content-token overlap fallback computes substantive keyword overlap excluding 100+ stopwords.

### 17. What happens if the model generates fewer questions than requested?
The system executes a sequential fallback retry loop, prompting the model specifically for the missing or failed question slots. If unrecoverable, it gracefully delivers the valid subset ($\ge 50\%$) with contiguous renumbering (`Q1, Q2, ...`) and a clear user notification.

### 18. Why is left-padding necessary for batched causal language models?
In causal decoder-only architectures like Qwen, tokens only attend to preceding tokens. If right-padding were used, real tokens would attend to padding tokens, corrupting attention weights. Left-padding aligns the active generation tokens at the rightmost position across all batch items.

### 19. How do you prevent student prompt injection attacks via the uploaded PDF?
PDF text is strictly separated into user prompt context blocks under explicit system instructions (`CRITICAL CONSTRAINTS: Grounding Only`). Furthermore, output generation is constrained by Pydantic schema validation; arbitrary instructions inside the PDF cannot alter application state.

### 20. What are the key limitations of GenQuiz 2.0?
It cannot extract text from scanned image-only PDFs without an external OCR tool; retrieval is lexical (BM25) rather than dense vector embedding; and the local model's maximum context is bounded to 15,000 characters to protect consumer GPU memory.

---

*Authored for the GenQuiz 2.0 Project Repository. Verified against project codebase, unit test suite (356 tests passing), and instrumented GPU runs. Earlier benchmark tables are labelled as reported in previous sessions.*
