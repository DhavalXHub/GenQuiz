"""
tests/test_intelligent_pdf_selection.py - Comprehensive Verification for Phase 2C.

Verifies:
1. Document segmentation preserving page references and sentence boundaries.
2. Heading detection and section tracking.
3. Running header / footer filtering across pages.
4. BM25 relevance ranking (relevant > irrelevant).
5. Heading relevance boost.
6. Multi-topic decomposition and topic coverage tracking.
7. Missing-topic / zero-coverage detection.
8. Diversity-aware selection (MMR) across pages and sections.
9. Duplicate and near-duplicate passage penalty (Jaccard).
10. Context budget enforcement with clean sentence boundaries.
11. Irrelevant passage exclusion.
12. Source-page and section metadata traceability markers and parsing.
13. Edge cases: empty text, scanned PDF, single page, repetitive text.
14. Topic mismatch behavior preservation (no silent hallucinations).
15. GeneratedQuestion / GeneratedQuiz provenance schema compatibility.
"""

import pytest
from pdf_processor import (
    is_likely_heading,
    filter_running_headers_and_footers,
    segment_document_into_passages,
    extract_subtopics,
    calculate_bm25_scores,
    score_passage_relevance,
    compute_jaccard_similarity,
    select_diverse_passages_mmr,
    assemble_prioritized_context,
    analyze_topic_coverage,
    prioritize_topic_passages,
    check_topic_in_text,
    get_topic_related_terms,
)
from local_model_service import parse_context_passages
from quiz_generator import (
    GeneratedQuestion,
    GeneratedQuiz,
    QuizGenerator,
    TopicMismatchError,
    DatasetManager,
)
from llm_service import LLMService


# ===========================================================================
# 1. Document Segmentation & Page Reference Preservation
# ===========================================================================

def test_pdf_segmentation_preserves_page_references():
    doc_dict = {
        "page_texts": {
            1: "1. Introduction to Machine Learning\nMachine learning is a subset of AI. It learns patterns from data.",
            2: "2. Supervised Learning Methods\nSupervised learning uses labeled training examples to fit models. Regression is one method.",
            3: "3. Neural Networks\nDeep neural networks consist of stacked layers of parameterized units. Backpropagation computes gradients.",
        },
        "total_pages": 3,
    }
    passages = segment_document_into_passages(doc_dict)
    assert len(passages) >= 3

    pages_found = {p["page"] for p in passages}
    assert 1 in pages_found
    assert 2 in pages_found
    assert 3 in pages_found

    for p in passages:
        assert "page" in p
        assert "section" in p
        assert "text" in p
        assert "char_count" in p
        assert len(p["text"]) > 0
        assert p["char_count"] == len(p["text"])


# ===========================================================================
# 2. Heading Detection & Section Tracking
# ===========================================================================

def test_heading_detection_and_section_tracking():
    # Valid headings
    assert is_likely_heading("1. Introduction")
    assert is_likely_heading("2.1 Model Architecture")
    assert is_likely_heading("Chapter 3: Attention Mechanisms")
    assert is_likely_heading("Section 4 - Training Pipeline")
    assert is_likely_heading("SYSTEM OVERVIEW")
    assert is_likely_heading("EVALUATION AND RESULTS")

    # Non-headings
    assert not is_likely_heading("This is a normal paragraph sentence that discusses model convergence in detail.")
    assert not is_likely_heading("is this a heading or just a question about the experiment?")
    assert not is_likely_heading("1234567890")
    assert not is_likely_heading("")

    # Section tracking during segmentation
    doc_dict = {
        "page_texts": {
            1: (
                "1. Background and Motivation\n"
                "Transformers were proposed to solve sequential bottlenecks in recurrent networks.\n\n"
                "2. Multi-Head Attention\n"
                "The attention mechanism maps queries and keys to attention weights. It attends to different representation subspaces."
            )
        },
        "total_pages": 1,
    }
    passages = segment_document_into_passages(doc_dict)
    sections = [p["section"] for p in passages]
    assert any("Background" in s or "Motivation" in s for s in sections)
    assert any("Multi-Head" in s or "Attention" in s for s in sections)


# ===========================================================================
# 3. Running Headers & Footers Removal
# ===========================================================================

def test_filter_running_headers_and_footers():
    pages = {
        1: ["GenQuiz Technical Whitepaper | Confidential", "1. Introduction to the system.", "Page 1 of 3"],
        2: ["GenQuiz Technical Whitepaper | Confidential", "2. System architecture and design.", "Page 2 of 3"],
        3: ["GenQuiz Technical Whitepaper | Confidential", "3. Empirical benchmarks and evaluation.", "Page 3 of 3"],
    }
    cleaned = filter_running_headers_and_footers(pages)

    for page_num, lines in cleaned.items():
        joined = " ".join(lines)
        assert "Confidential" not in joined
        assert "Page 1 of 3" not in joined
        assert "Page 2 of 3" not in joined
        assert "Page 3 of 3" not in joined
        # Core substantive content must remain
        assert any("Introduction" in line or "architecture" in line or "benchmarks" in line for line in lines)


# ===========================================================================
# 4. BM25 Scoring & Ranking
# ===========================================================================

def test_bm25_scoring_and_ranking():
    passages = [
        {"text": "The transformer uses self-attention mechanisms to compute representations of input sequences efficiently.", "page": 1, "section": "Architecture"},
        {"text": "Photosynthesis is the biochemical process by which green plants convert light into chemical energy.", "page": 2, "section": "Biology"},
        {"text": "The quick brown fox jumps over the lazy dog in the sunny park.", "page": 3, "section": "General"},
    ]
    query_terms = get_topic_related_terms("Transformers and Self-Attention")
    scores = calculate_bm25_scores(passages, query_terms)

    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert scores[1] == pytest.approx(0.0, abs=1e-5) or scores[0] > 5 * scores[1]


# ===========================================================================
# 5. Heading Relevance Boost
# ===========================================================================

def test_heading_boost_in_relevance_scoring():
    query_terms = ["attention", "transformer", "neural"]
    bm25_score = 5.0
    body_text = "The model uses multi-head attention layers with residual connections for stable gradient propagation."

    passage_with_heading = {
        "text": body_text,
        "page": 1,
        "section": "Multi-Head Attention Layers",
    }
    passage_without_heading = {
        "text": body_text,
        "page": 1,
        "section": "General Overview",
    }

    score_with = score_passage_relevance(passage_with_heading, bm25_score, query_terms)
    score_without = score_passage_relevance(passage_without_heading, bm25_score, query_terms)

    assert score_with > score_without


# ===========================================================================
# 6. Multi-Topic Decomposition & Subtopic Extraction
# ===========================================================================

def test_multi_topic_decomposition():
    compound_prompt = "Transformers, Attention Mechanisms, and Residual Connections"
    subtopics = extract_subtopics(compound_prompt)

    assert len(subtopics) >= 2
    lower_subs = [s.lower() for s in subtopics]
    assert any("transformer" in s for s in lower_subs)
    assert any("attention" in s for s in lower_subs)


# ===========================================================================
# 7. Topic Coverage Analysis & Missing Topics Detection
# ===========================================================================

def test_missing_topic_detection():
    passages = [
        {"text": "Attention mechanisms allow transformers to weight input tokens dynamically.", "page": 1, "section": "Attention"},
        {"text": "Self-attention computes query, key, and value matrices for each token.", "page": 1, "section": "Attention"},
    ]
    # Topic requested includes both attention and quantum computing
    coverage = analyze_topic_coverage(passages, "Attention Mechanisms and Quantum Computing")

    assert coverage["has_full_coverage"] is False
    assert len(coverage["missing_topics"]) >= 1
    assert any("quantum" in t.lower() for t in coverage["missing_topics"])


# ===========================================================================
# 8. Diversity-Aware Selection (MMR) Across Pages and Sections
# ===========================================================================

def test_diversity_aware_selection_mmr_multipage():
    passages = [
        # 3 passages on Section A (Page 1) with similar wording
        {"text": "Self-attention connects tokens across positions in the input sequence. It computes dot products.", "page": 1, "section": "Self-Attention"},
        {"text": "Self-attention connects tokens across all input positions. Scaled dot-product attention is applied.", "page": 1, "section": "Self-Attention"},
        {"text": "Self-attention links positions across sequences. It uses scaled dot-product attention scoring.", "page": 1, "section": "Self-Attention"},
        # 1 passage on Section B (Page 2) with distinct topic coverage
        {"text": "Positional encodings provide positional information to token vectors using sinusoidal frequencies.", "page": 2, "section": "Positional Encoding"},
    ]
    relevance_scores = [10.0, 9.8, 9.5, 8.5]

    selected = select_diverse_passages_mmr(
        passages,
        relevance_scores,
        max_passages=2,
        lambda_param=0.6,
    )

    assert len(selected) == 2
    # Second selected passage should be the positional encoding from Page 2 due to MMR diversity penalty
    sections_selected = {p["section"] for p in selected}
    assert "Self-Attention" in sections_selected
    assert "Positional Encoding" in sections_selected


# ===========================================================================
# 9. Duplicate & Near-Duplicate Penalty (Jaccard)
# ===========================================================================

def test_duplicate_passage_penalty():
    text_a = "Feed-forward networks consist of two linear transformations with a ReLU activation in between."
    text_b = "Feed-forward networks consist of two linear transformations with a ReLU activation in between."

    sim = compute_jaccard_similarity(text_a, text_b)
    assert sim == pytest.approx(1.0, abs=1e-3)

    passages = [
        {"text": text_a, "page": 1, "section": "FFN"},
        {"text": text_b, "page": 1, "section": "FFN"},
        {"text": "Layer normalization stabilizes hidden state dynamics across neural network training.", "page": 2, "section": "Normalization"},
    ]
    scores = [10.0, 9.9, 7.0]

    selected = select_diverse_passages_mmr(passages, scores, max_passages=2, lambda_param=0.5)
    # The duplicate must NOT be selected second
    assert len(selected) == 2
    assert selected[0]["section"] == "FFN"
    assert selected[1]["section"] == "Normalization"


# ===========================================================================
# 10. Context Budget Enforcement & Clean Sentence Truncation
# ===========================================================================

def test_context_budget_clean_sentence_boundaries():
    passages = [
        {
            "text": "First sentence here. Second sentence discusses gradients. Third sentence explores learning rates. Fourth sentence covers Adam.",
            "page": 1,
            "section": "Optimization",
        },
        {
            "text": "Fifth sentence discusses weight decay. Sixth sentence covers dropout regularization. Seventh sentence is very long.",
            "page": 2,
            "section": "Regularization",
        },
    ]

    budget = 180
    context = assemble_prioritized_context(passages, char_limit=budget)
    assert len(context) <= budget + 80  # Reasonable boundary allowance
    # Must end cleanly with punctuation, not truncated mid-word
    stripped = context.strip()
    assert stripped[-1] in {".", "!", "?", "]"}


# ===========================================================================
# 11. Irrelevant Passage Exclusion
# ===========================================================================

def test_irrelevant_passage_exclusion():
    doc_dict = {
        "page_texts": {
            1: "The transformer architecture relies entirely on attention mechanisms to draw global dependencies.",
            2: "Corporate finance involves managing financial activities and investing in viable capital projects.",
            3: "Modern accounting principles require accurate balance sheet records and auditing.",
        },
        "total_pages": 3,
    }

    res = prioritize_topic_passages(doc_dict, "Transformers Attention", char_limit=2000)
    assert res["has_topic_match"] is True
    prioritized_text = res["prioritized_text"]
    assert "transformer architecture" in prioritized_text.lower()
    # Irrelevant finance passages should be excluded or ranked lower
    assert res["matched_pages"] == [1]


# ===========================================================================
# 12. Source-Page and Section Metadata Traceability Markers & Parsing
# ===========================================================================

def test_source_metadata_markers_and_parsing():
    passages = [
        {"text": "Self-attention computes weighted values.", "page": 3, "section": "Attention Mechanism"},
        {"text": "Residual connections add inputs to outputs.", "page": 5, "section": "Residuals"},
    ]
    context = assemble_prioritized_context(passages, char_limit=1000)

    assert "=== [Source: Page 3 | Section: Attention Mechanism] ===" in context
    assert "=== [Source: Page 5 | Section: Residuals] ===" in context

    # Test parsing in local_model_service
    parsed = parse_context_passages(context)
    assert len(parsed) == 2
    assert parsed[0]["page"] == 3
    assert parsed[0]["section"] == "Attention Mechanism"
    assert "Self-attention" in parsed[0]["text"]
    assert parsed[1]["page"] == 5
    assert parsed[1]["section"] == "Residuals"
    assert "Residual connections" in parsed[1]["text"]


# ===========================================================================
# 13. Edge Cases: Empty Text, Scanned PDF, Single Page, Repetitive Text
# ===========================================================================

def test_edge_cases_empty_and_scanned_pdf():
    # Completely empty doc
    empty_doc = {"page_texts": {1: ""}, "total_pages": 1}
    res_empty = prioritize_topic_passages(empty_doc, "Deep Learning")
    assert res_empty["has_topic_match"] is False
    assert "0 keyword matches" in res_empty["warning"]

    # Scanned PDF simulated (all whitespace or short metadata only)
    scanned_doc = {"page_texts": {1: "   \n\n   ", 2: "Page 2"}, "total_pages": 2}
    res_scanned = prioritize_topic_passages(scanned_doc, "Deep Learning")
    assert res_scanned["has_topic_match"] is False

    # Single-page PDF
    single_doc = {
        "page_texts": {1: "1. Overview\nConvolutional networks process pixel matrices through spatial kernels."},
        "total_pages": 1,
    }
    res_single = prioritize_topic_passages(single_doc, "Convolutional Networks")
    assert res_single["has_topic_match"] is True
    assert res_single["matched_pages"] == [1]

    # Highly repetitive text
    repetitive_doc = {
        "page_texts": {1: "Deep learning models are trained with gradient descent. " * 30},
        "total_pages": 1,
    }
    res_rep = prioritize_topic_passages(repetitive_doc, "Deep Learning")
    assert res_rep["has_topic_match"] is True


# ===========================================================================
# 14. Topic Mismatch Behavior Preserved
# ===========================================================================

def test_topic_mismatch_behavior_preserved():
    doc_dict = {
        "page_texts": {
            1: "The transformer model utilizes multi-head attention to map sequence dependencies."
        },
        "total_pages": 1,
    }
    # Requesting an unrelated topic must yield has_topic_match = False
    res = prioritize_topic_passages(doc_dict, "Ancient Egyptian Archaeology")
    assert res["has_topic_match"] is False
    assert res["match_count"] == 0
    assert "0 keyword matches" in res["warning"]

    # In QuizGenerator pipeline, it must raise TopicMismatchError
    from unittest.mock import MagicMock
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.provider = "groq"
    mock_llm.has_active_credentials.return_value = True
    generator = QuizGenerator(dataset_manager=DatasetManager(), llm_service=mock_llm)
    with pytest.raises(TopicMismatchError) as exc_info:
        generator.generate_quiz(
            pdf_text_or_dict=doc_dict,
            user_prompt="Generate 3 questions on Ancient Egyptian Archaeology",
        )
    assert "Ancient Egyptian Archaeology" in str(exc_info.value)


# ===========================================================================
# 15. GeneratedQuestion & GeneratedQuiz Provenance Schema Compatibility
# ===========================================================================

def test_generated_question_and_quiz_provenance_schema():
    q = GeneratedQuestion(
        question_id="Q1",
        question="What is the function of the query vector in self-attention?",
        question_type="Short Answer",
        correct_answer="It determines attention scores against keys.",
        explanation="The query is multiplied by keys to produce attention weights.",
        topic="Transformers",
        difficulty="Medium",
        source_page=2,
        source_section="Attention Mechanism",
    )
    assert q.source_page == 2
    assert q.source_section == "Attention Mechanism"

    quiz = GeneratedQuiz(
        title="Transformers Quiz",
        topic="Transformers",
        difficulty="Medium",
        questions=[q],
        source_grounding="PDF Document",
        selected_sections=["Attention Mechanism"],
        topic_coverage={"transformers": 5, "attention": 4},
        missing_topics=[],
        validation_notes=["Grounding confirmed"],
    )
    assert quiz.selected_sections == ["Attention Mechanism"]
    assert quiz.topic_coverage["transformers"] == 5
    assert quiz.missing_topics == []


# ===========================================================================
# 16. Fix 1: Cloud Question Provenance & Reference Sanitization
# ===========================================================================

def test_cloud_prompt_schema_includes_provenance():
    """Verify that build_system_prompt asks for source_page and source_section."""
    gen = QuizGenerator(dataset_manager=DatasetManager(), llm_service=LLMService(provider="groq", api_key="fake"))
    prompt = gen.build_system_prompt([])
    assert "source_page" in prompt
    assert "source_section" in prompt
    assert "PROVENANCE ATTRIBUTION" in prompt


def test_extract_valid_source_markers():
    """Verify that source markers are accurately parsed from context text."""
    from quiz_generator import extract_valid_source_markers
    context = (
        "=== [Source: Page 1 | Section: Introduction] ===\nText here.\n\n"
        "=== [Source: Page 3 | Section: 2. Attention Mechanism] ===\nMore text."
    )
    markers = extract_valid_source_markers(context)
    assert len(markers) == 2
    assert markers[0]["page"] == 1
    assert markers[0]["section"] == "Introduction"
    assert markers[1]["page"] == 3
    assert markers[1]["section"] == "2. Attention Mechanism"


def test_validate_and_clean_provenance_rules():
    """Verify provenance cleaning rules for valid, fabricated, and missing references."""
    from quiz_generator import validate_and_clean_provenance
    markers = [
        {"page": 2, "section": "Self-Attention"},
        {"page": 5, "section": "Optimization"},
    ]

    # Valid exact match
    p, s = validate_and_clean_provenance(2, "Self-Attention", markers)
    assert p == 2
    assert s == "Self-Attention"

    # Valid page with partial/unambiguous section
    p, s = validate_and_clean_provenance(2, "attention", markers)
    assert p == 2
    assert s == "Self-Attention"

    # Fabricated nonexistent page number -> sanitized to (None, None)
    p, s = validate_and_clean_provenance(99, "Self-Attention", markers)
    assert p is None
    assert s is None

    # Fabricated section on a valid page with multiple sections
    multi_markers = [
        {"page": 2, "section": "Self-Attention"},
        {"page": 2, "section": "Feed-Forward Networks"},
    ]
    p, s = validate_and_clean_provenance(2, "Quantum Computing", multi_markers)
    assert p is None
    assert s is None

    # Missing provenance -> honest (None, None)
    p, s = validate_and_clean_provenance(None, None, markers)
    assert p is None
    assert s is None

    # Continuous text without markers: empty markers return (None, None)
    p, s = validate_and_clean_provenance(1, "General", [])
    assert p is None
    assert s is None

    # Continuous text without markers: Page > 1 on unpaged document is rejected
    p, s = validate_and_clean_provenance(4, "General", [])
    assert p is None
    assert s is None

    # Fix 2: Explicit invalid section on single-section page MUST be rejected to (None, None)
    single_markers = [{"page": 2, "section": "Self-Attention"}]
    p, s = validate_and_clean_provenance(2, "Invalid Fabricated Section", single_markers)
    assert p is None
    assert s is None

    # Fix 2: Missing section on valid page retains page without inventing a section
    p, s = validate_and_clean_provenance(2, None, single_markers)
    assert p == 2
    assert s is None

    # Fix 2: Section-only marker matches when raw_page is None
    section_only_markers = [{"page": None, "section": "Attention Mechanism"}]
    p, s = validate_and_clean_provenance(None, "Attention Mechanism", section_only_markers)
    assert p is None
    assert s == "Attention Mechanism"

    # Fix 2: Section-only marker rejects invalid section
    p, s = validate_and_clean_provenance(None, "Invalid Section", section_only_markers)
    assert p is None
    assert s is None

    # Fix 2: Model hallucinating Page 1 on section-only marker is rejected
    p, s = validate_and_clean_provenance(1, "Attention Mechanism", section_only_markers)
    assert p is None
    assert s is None


def test_cloud_generation_provenance_parsing_valid_fabricated_missing():
    """Verify that Cloud generation validates, sanitizes, and honestly handles provenance."""
    from unittest.mock import MagicMock
    from quiz_generator import QuizGenerator

    context_text = (
        "=== [Source: Page 2 | Section: Self-Attention] ===\n"
        "The self-attention mechanism maps queries and keys to attention weights.\n\n"
        "=== [Source: Page 4 | Section: Positional Encoding] ===\n"
        "Positional encodings provide token order using sinusoidal functions."
    )
    doc_dict = {
        "page_texts": {
            2: "=== [Source: Page 2 | Section: Self-Attention] ===\nThe self-attention mechanism maps queries and keys to attention weights.",
            4: "=== [Source: Page 4 | Section: Positional Encoding] ===\nPositional encodings provide token order using sinusoidal functions."
        },
        "total_pages": 4,
    }

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.provider = "groq"
    mock_llm.model = "llama-3.3-70b-versatile"
    mock_llm.has_active_credentials.return_value = True

    # Return 3 questions:
    # Q1: Valid reference (Page 2, Self-Attention)
    # Q2: Fabricated reference (Page 99, Nonexistent Section) -> should be sanitized to None
    # Q3: Missing reference (None, None) -> honest None
    mock_response = {
        "title": "Cloud Provenance Test",
        "topic": "Transformers",
        "difficulty": "Medium",
        "questions": [
            {
                "question_id": "Q1",
                "question": "What is the function of the self-attention mechanism?",
                "question_type": "Short Answer",
                "options": None,
                "correct_answer": "Maps queries and keys to attention weights",
                "explanation": "Described in source section.",
                "topic": "Transformers",
                "difficulty": "Medium",
                "source_page": 2,
                "source_section": "Self-Attention",
            },
            {
                "question_id": "Q2",
                "question": "How does positional encoding provide sequence order?",
                "question_type": "Short Answer",
                "options": None,
                "correct_answer": "Using sinusoidal frequency functions",
                "explanation": "Described in source section.",
                "topic": "Transformers",
                "difficulty": "Medium",
                "source_page": 99,
                "source_section": "Hallucinated Section",
            },
            {
                "question_id": "Q3",
                "question": "Why are positional encodings added to token representations?",
                "question_type": "Short Answer",
                "options": None,
                "correct_answer": "To preserve word order in sequences",
                "explanation": "Described in source section.",
                "topic": "Transformers",
                "difficulty": "Medium",
                "source_page": None,
                "source_section": None,
            },
        ],
    }
    mock_llm.generate_json.return_value = (mock_response, None)

    gen = QuizGenerator(dataset_manager=DatasetManager(), llm_service=mock_llm)
    quiz = gen.generate_quiz(
        pdf_text_or_dict=doc_dict,
        user_prompt="Generate 3 Short Answer questions on Transformers.",
    )

    assert len(quiz.questions) == 3
    # Q1: Valid reference preserved
    assert quiz.questions[0].source_page == 2
    assert quiz.questions[0].source_section == "Self-Attention"

    # Q2: Fabricated Page 99 sanitized to None (never displayed)
    assert quiz.questions[1].source_page is None
    assert quiz.questions[1].source_section is None

    # Q3: Missing reference left honestly as None
    assert quiz.questions[2].source_page is None
    assert quiz.questions[2].source_section is None


# ===========================================================================
# 17. Fix 2: BM25 Multi-Word Phrase Matching
# ===========================================================================

def test_bm25_multi_word_phrase_matching_vs_unrelated():
    """Passage containing exact technical phrase receives strong BM25 score while unrelated gets 0."""
    passages = [
        {"text": "Deep neural networks use positional encoding to inject sequence position into token vectors.", "page": 1},
        {"text": "Photosynthesis converts carbon dioxide and sunlight into biochemical sugars in plants.", "page": 2},
    ]
    scores = calculate_bm25_scores(passages, ["positional encoding"])
    assert scores[0] > 0.5
    assert scores[1] == 0.0


def test_bm25_phrase_matching_ranks_higher_than_separated_words():
    """Passage with exact consecutive phrase ranks higher than passage with words scattered apart."""
    passages = [
        {"text": "The architecture introduces positional encoding to map token sequences.", "page": 1},
        {"text": "Positional vectors are normalized, and later in the chapter, categorical encoding is explained.", "page": 2},
    ]
    # Query with both phrase and constituent unigrams
    query = ["positional encoding", "positional", "encoding"]
    scores = calculate_bm25_scores(passages, query)

    # Passage 1 (exact phrase) must rank strictly higher than Passage 2 (scattered words)
    assert scores[0] > scores[1]


def test_bm25_overlapping_phrases_and_repeated_occurrences():
    """Evaluates phrase matching on overlapping n-grams and repeated occurrences."""
    passages = [
        {"text": "Convolutional neural network models apply 2D spatial convolution filters.", "page": 1},
        {"text": "Gradient descent minimizes loss. Stochastic gradient descent accelerates gradient descent convergence.", "page": 2},
    ]
    # Overlapping phrases
    scores_overlap = calculate_bm25_scores(passages, ["convolutional neural", "neural network"])
    assert scores_overlap[0] > 0.5
    assert scores_overlap[1] == 0.0

    # Repeated phrase occurrences
    scores_rep = calculate_bm25_scores(passages, ["gradient descent"])
    assert scores_rep[1] > 0.8
    assert scores_rep[0] == 0.0


# ===========================================================================
# 18. Fix 3: Normalize Raw String PDF Input
# ===========================================================================

def test_raw_string_input_uses_intelligent_pipeline():
    """Raw text strings run through the full segmentation, BM25, and MMR pipeline."""
    raw_text = (
        "1. Introduction to Attention\n"
        "The transformer model employs multi-head self-attention mechanisms to learn sequence representations."
    )
    from unittest.mock import MagicMock
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.provider = "groq"
    mock_llm.model = "llama-3.3-70b-versatile"
    mock_llm.has_active_credentials.return_value = True
    mock_llm.generate_json.return_value = ({
        "title": "Raw String Quiz",
        "topic": "Transformers",
        "difficulty": "Easy",
        "questions": [{
            "question_id": "Q1",
            "question": "What mechanism does the transformer employ?",
            "question_type": "Short Answer",
            "options": None,
            "correct_answer": "Multi-head self-attention",
            "explanation": "From the source passage.",
            "topic": "Transformers",
            "difficulty": "Easy",
            "source_page": None,
            "source_section": "1. Introduction to Attention"
        }]
    }, None)

    gen = QuizGenerator(dataset_manager=DatasetManager(), llm_service=mock_llm)
    quiz = gen.generate_quiz(
        pdf_text_or_dict=raw_text,
        user_prompt="Generate 1 Short Answer question on Transformers.",
    )
    assert isinstance(quiz, GeneratedQuiz)
    assert len(quiz.questions) == 1
    # Raw unpaged text honestly reports source_page as None (never Page 1)
    assert quiz.questions[0].source_page is None
    assert "Introduction" in quiz.questions[0].source_section
    assert len(quiz.selected_sections) >= 1


def test_raw_string_input_topic_mismatch_behavior():
    """Raw string input with topic mismatch raises TopicMismatchError with clear warning."""
    from unittest.mock import MagicMock
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.provider = "groq"
    mock_llm.has_active_credentials.return_value = True

    gen = QuizGenerator(dataset_manager=DatasetManager(), llm_service=mock_llm)
    with pytest.raises(TopicMismatchError) as exc_info:
        gen.generate_quiz(
            pdf_text_or_dict="This document only covers database transactions and SQL indexing.",
            user_prompt="Generate 2 questions on Quantum Physics.",
        )
    assert "Quantum Physics" in str(exc_info.value)


def test_raw_string_empty_and_whitespace_input():
    """Empty or whitespace-only raw string raises TopicMismatchError cleanly."""
    from unittest.mock import MagicMock
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.provider = "groq"
    mock_llm.has_active_credentials.return_value = True

    gen = QuizGenerator(dataset_manager=DatasetManager(), llm_service=mock_llm)
    with pytest.raises(TopicMismatchError):
        gen.generate_quiz(
            pdf_text_or_dict="    \n\t   ",
            user_prompt="Generate 1 question on Machine Learning.",
        )


# ===========================================================================
# 19. Phase 2C Final Provenance Correction Verification
# ===========================================================================

def test_raw_text_never_emits_page_one_source_marker():
    """Unpaged raw text segmentation and assembly emits section-only markers without Page 1."""
    raw_text = (
        "1. Attention Mechanism\n"
        "Attention allows models to dynamically weigh the importance of different tokens.\n\n"
        "2. Multi-Head Architecture\n"
        "Multi-head attention projects queries, keys, and values into multiple subspaces."
    )
    passages = segment_document_into_passages(raw_text)
    assert len(passages) >= 2
    for p in passages:
        assert p.get("page") is None
        assert p.get("has_page_number") is False

    context = assemble_prioritized_context(passages)
    assert "Page 1" not in context
    assert "Page" not in context
    assert "=== [Source: Section: 1. Attention Mechanism] ===" in context
    assert "=== [Source: Section: 2. Multi-Head Architecture] ===" in context


def test_local_context_parsing_handles_section_only_and_context_markers():
    """parse_context_passages correctly parses section-only and context markers with page=None."""
    context_str = (
        "=== [Source: Section: Attention Mechanism] ===\n"
        "Attention mechanisms compute scaled dot-product scores between queries and keys.\n\n"
        "=== [Source: Context] ===\n"
        "General background text without a specific section heading."
    )
    parsed = parse_context_passages(context_str)
    assert len(parsed) == 2
    assert parsed[0]["page"] is None
    assert parsed[0]["section"] == "Attention Mechanism"
    assert parsed[1]["page"] is None
    assert parsed[1]["section"] == "General"


def test_pdf_export_honest_provenance_display():
    """generate_assessment_pdf formats page+section, section-only, and neither correctly."""
    from export_utils import generate_assessment_pdf

    q_both = GeneratedQuestion(
        question_id="Q1",
        question="What is self-attention?",
        question_type="Short Answer",
        correct_answer="Query-key dot product",
        explanation="Described in section.",
        topic="Transformers",
        difficulty="Easy",
        source_page=2,
        source_section="Self-Attention",
    )
    q_sec_only = GeneratedQuestion(
        question_id="Q2",
        question="What is multi-head attention?",
        question_type="Short Answer",
        correct_answer="Multiple attention heads",
        explanation="Described in section.",
        topic="Transformers",
        difficulty="Easy",
        source_page=None,
        source_section="Multi-Head Architecture",
    )
    q_neither = GeneratedQuestion(
        question_id="Q3",
        question="What is deep learning?",
        question_type="Short Answer",
        correct_answer="Neural network training",
        explanation="Described in text.",
        topic="Transformers",
        difficulty="Easy",
        source_page=None,
        source_section=None,
    )

    test_quiz = GeneratedQuiz(
        title="Provenance Test Quiz",
        topic="Transformers",
        difficulty="Easy",
        questions=[q_both, q_sec_only, q_neither],
        source_grounding="Context grounding text",
        dataset_example_ids=[],
    )

    pdf_bytes = generate_assessment_pdf(test_quiz)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000

    # Using pymupdf to inspect rendered text in exported PDF
    import pymupdf
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    all_text = "\n".join(page.get_text() for page in doc)

    # Q1: Both page and section displayed
    assert "Page 2 | Section: Self-Attention" in all_text

    # Q2: Section displayed without page number
    assert "Document Source: Section: Multi-Head Architecture" in all_text
    assert "Page None" not in all_text
    assert "Page 1 | Section: Multi-Head" not in all_text

    # Q3: Neither available -> no source citation
    assert all_text.count("Document Source:") == 2


def test_genuine_pdf_page_references_intact():
    """Genuine PDF dictionaries retain physical page numbers across segmentation and assembly."""
    pdf_dict = {
        "page_texts": {
            1: "1. Overview of Transformers\nTransformers replace recurrence with self-attention.",
            2: "2. Positional Encodings\nPositional encodings provide positional order to tokens.",
            3: "3. Feed-Forward Networks\nEach layer contains fully connected feed-forward networks.",
        },
        "total_pages": 3,
        "text": "Full document text",
        "has_page_numbers": True,
        "is_valid": True,
    }
    passages = segment_document_into_passages(pdf_dict)
    assert len(passages) >= 3
    for p in passages:
        assert p.get("page") in (1, 2, 3)
        assert p.get("has_page_number") is True

    context = assemble_prioritized_context(passages)
    assert "=== [Source: Page 1 | Section: 1. Overview of Transformers] ===" in context
    assert "=== [Source: Page 2 | Section: 2. Positional Encodings] ===" in context
    assert "=== [Source: Page 3 | Section: 3. Feed-Forward Networks] ===" in context


def test_strict_section_validation_all_scenarios():
    """Verify all scenarios for validate_and_clean_provenance."""
    from quiz_generator import validate_and_clean_provenance

    # Setup realistic markers from a 3-page PDF context
    valid_markers = [
        {"page": 1, "section": "Introduction"},
        {"page": 2, "section": "Self-Attention Mechanism"},
        {"page": 2, "section": "Scaled Dot-Product"},
        {"page": 3, "section": "Conclusion"},
    ]

    # Scenario 1: Valid page + valid exact section
    p, s = validate_and_clean_provenance(2, "Self-Attention Mechanism", valid_markers)
    assert p == 2
    assert s == "Self-Attention Mechanism"

    # Scenario 2: Valid page + valid substring section
    p, s = validate_and_clean_provenance(2, "Scaled Dot-Product", valid_markers)
    assert p == 2
    assert s == "Scaled Dot-Product"

    # Scenario 3: Valid page with single section, but explicit INVALID section -> MUST BE (None, None)
    p, s = validate_and_clean_provenance(1, "Hallucinated Section", valid_markers)
    assert p is None
    assert s is None

    # Scenario 4: Valid page with multiple sections, explicit INVALID section -> MUST BE (None, None)
    p, s = validate_and_clean_provenance(2, "Hallucinated Section", valid_markers)
    assert p is None
    assert s is None

    # Scenario 5: Valid page with omitted/None section -> returns (page, None), never fabricates section
    p, s = validate_and_clean_provenance(1, None, valid_markers)
    assert p == 1
    assert s is None

    # Scenario 6: Nonexistent page -> (None, None)
    p, s = validate_and_clean_provenance(99, "Introduction", valid_markers)
    assert p is None
    assert s is None

    # Scenario 7: Malformed page -> (None, None)
    p, s = validate_and_clean_provenance("not-a-number", "Introduction", valid_markers)
    assert p is None
    assert s is None

    # Scenario 8: Section-only markers (raw text)
    sec_markers = [
        {"page": None, "section": "Cross-Attention"},
        {"page": None, "section": "Layer Normalization"},
    ]
    # Matched section-only -> (None, matched_section)
    p, s = validate_and_clean_provenance(None, "Cross-Attention", sec_markers)
    assert p is None
    assert s == "Cross-Attention"

    # Invalid section-only -> (None, None)
    p, s = validate_and_clean_provenance(None, "Invalid Section", sec_markers)
    assert p is None
    assert s is None

    # Model reports Page 1 when context is unpaged section-only -> rejected to (None, None)
    p, s = validate_and_clean_provenance(1, "Cross-Attention", sec_markers)
    assert p is None
    assert s is None


