# GenQuiz 2.0 — Demonstration Guide (5–7 minutes)

## Before you start (2 minutes, off-camera)

1. `streamlit run app.py --server.port 8502` and open http://localhost:8502.
2. Sidebar → **Target LLM Provider** → **Fine-Tuned Local Model (QLoRA / PEFT)**. The green status box should show **Precision: BF16/FP16, LoRA merged in memory**.
3. **Warm the model:** generate one throw-away quiz. The first generation in a fresh process includes loading the model (measured ~60 s for 5 questions); later quizzes take ~10–20 s.
4. PDF to use: **`sample_documents/attention_and_transformers.pdf`**. It has 2 pages and 5 numbered sections (Introduction, Self-Attention, Multi-Head Attention, Positional Encoding, Feed-Forward/Residual).

Fallback: if no GPU is available, select **Groq** with a valid key. Demo Mode works offline but does not use the PDF, and adaptive practice is disabled in it.

## Demo sequence

| Time | Step | What to do | What to point out |
|---|---|---|---|
| 0:00 | **Intro** | Show the four tabs and the workflow caption under the title. | Upload → quiz or diagnostic → targeted practice → progress. |
| 0:30 | **A. Standard quiz** | Upload the PDF. Prompt: *"Generate 5 questions about Transformers. Include 3 MCQ and 2 True/False questions. Use medium difficulty."* → **🚀 Generate Quiz**. | Prompt parser preview (count, types, difficulty); progress bar; each question's 📍 page/section and its verification badge ("re-checked", never "verified correct"). |
| 1:30 | Submit & export | Answer, **✅ Submit Answers & Evaluate**, then **📥 Download Assessment Report**. | Per-question feedback with explanations; the AI answer-key notice; ⏱️ Performance Breakdown (prefill vs decode, retries, VRAM). |
| 2:15 | **B. Assistant** | Chat tab: *"Create 4 MCQs on attention"* → *"Make the questions more difficult"* → *"Generate 2 additional questions"* → *"Explain why the answer to question 1 is correct"*. | Intent detection; difficulty change regenerates; additions are deduplicated; explanations are instant (no regeneration). |
| 3:15 | **C. Diagnostic** | 🩺 tab → keep the PDF → 10 questions, Medium → **Start**. Answer one section's questions wrong on purpose → **Submit**. | Topics come from the PDF's own headings; the chart; Strong/Developing/Weak; *tentative* when a topic has <2 questions; mapping basis on each review item. |
| 4:30 | **D. Adaptive** | 📈 tab: the weak topic is pre-selected and difficulty is **Easy** with its reason → **🎯 Generate Adaptive Quiz** → answer → **Submit Practice Quiz**. | Questions only from that section; the "enough material for about 2 questions" notice; no repeats of diagnostic questions. |
| 5:30 | Progress | Scroll to **Learning progress**; optionally generate a second practice quiz. | Topic table: Diagnostic vs Latest, change in percentage points, Improved; difficulty rises after strong results; learning history. |
| 6:15 | **Honesty & wrap-up** | Point to the answer-key notice and badges. | The local model's answer keys can be wrong (~50–65% judged correct in blinded tests); checks reduce but don't eliminate errors. |

## Expected outputs on the sample PDF (local model, measured)

- **Standard quiz:** 5/5 questions in the requested 3 MCQ + 2 T/F mix, citing pages 1–2.
- **Diagnostic:** 10 questions spread across all 5 sections (37–47 s including the first load).
- **Adaptive:** 2 questions per practice quiz for these short sections (5.7–15.7 s). The targeted topic moves from its diagnostic score to the new score; in the test runs it went 0% → 100% when answered correctly.
- **Exact questions vary between runs** (sampling at temperature 0.4).

## AI/ML architecture in one minute

- **Retrieval:**
  - PyMuPDF extracts the text.
  - Section-level passages are split at numbered headings.
  - BM25 ranks passages, with heading bonuses.
  - MMR (λ = 0.65) keeps the selected passages diverse.
- **Local generation:**
  - Qwen2.5-1.5B-Instruct with a LoRA adapter (r = 16, α = 32, all attention and MLP projections), trained with QLoRA SFT on a 50-question dataset.
  - At inference the adapter is merged in memory (BF16), about 2× faster decoding with equivalent outputs.
  - Questions are generated in parallel micro-batches of 4, with type-aware token budgets.
- **Validation:** Pydantic schema checks, MCQ structure and placeholder filters, duplicate checks, provenance sanitising, and bounded retries with partial delivery.
- **Verification:** advisory source checks, a local self-check (the model re-answers each question from its passage in two option orders), and a cloud review call; the thresholds were calibrated on blind-graded questions.
- **Learning layer:**
  - The diagnostic maps each question to a document topic and produces topic-wise analysis.
  - Adaptive practice builds a sub-document of the weak sections, sets difficulty from the evidence, and avoids repeats.
  - Progress compares each topic with the first diagnostic.

## Likely evaluator questions

1. **Why a 1.5B local model?** It runs privately on a 6 GB laptop GPU. The LoRA adapter teaches the output format and distractor style; the facts come from the PDF at inference time.
2. **What does the LoRA merge change?** It folds the adapter into the base weights in memory: about 2× faster decoding, 190 MB less VRAM, and numerically equivalent outputs (KL 0.0007). It's blind-graded equal on accuracy, and `LOCAL_MERGE_LORA=0` rolls it back.
3. **Does grounding guarantee correct answers?** No. Grounding limits what the model sees but not what it concludes. Blinded grading put the local model's answer keys at roughly 50–65% correct, which is why every question carries a verification status and the UI shows a notice.
4. **Why not reject questions using keyword overlap?** We measured it: lexical checks rejected 27–60% of *correct* keys. They're kept as advisory notes only.
5. **How are weak topics decided?** From submitted answers only, pooling the newest attempts until each topic has ≥2 questions. Fewer than that is labelled *tentative*. Topics come from the PDF's headings; nothing is invented.
6. **How does difficulty adapt?** Below 50% gives Easy, 50–74% Medium, 75% and above Hard. With fewer than 2 answered questions the default is Medium, so no decision rests on one question.
7. **How do you avoid repeated questions?** Earlier questions on the document go to the generator's duplicate checks, and a final filter catches anything left. In the real runs there were 0 repeats across two practice rounds.
8. **Where is progress stored?** In Streamlit session state, keyed by a document fingerprint. It survives tab switches but not a session reset; a persistent store is the next step.
9. **What's tested?** 356 automated tests (model calls mocked) plus real local-model smoke tests through the UI for all four workflows. The cloud paths are mock-tested only.
