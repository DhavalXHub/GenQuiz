"""
pdf_processor.py - PDF Text Extraction and Analysis for GenQuiz using PyMuPDF.

Features:
- Extracts page-by-page text with page labels
- Validates readability (detects scanned image-only or empty PDFs)
- Handles large PDFs safely by limiting context window with explicit user notice
- Topic-aware passage prioritization: ranks pages by relevance to requested topic
- Detects if uploaded document lacks sufficient content for the requested topic
- Generates a preview snippet for UI inspection
- Never claims OCR support (explicitly warns if scanned)
"""

from typing import Dict, Any, Optional, Union, List, Set, Tuple
import io
import re
import math

_PASSAGES_CACHE: Dict[str, Any] = {}
import pymupdf


def extract_text_from_pdf(
    pdf_source: Union[bytes, io.BytesIO, str],
    max_chars: int = 15000,
    min_chars: int = 50
) -> Dict[str, Any]:
    """
    Extracts text from a PDF file stream, bytes, or path using PyMuPDF.
    
    Args:
        pdf_source: File path, bytes, or BytesIO from file uploader.
        max_chars: Maximum characters to send to LLM context (prevents context blowout/cost).
        min_chars: Minimum threshold to distinguish readable text from empty/scanned PDFs.
        
    Returns:
        dict containing:
            - is_valid (bool)
            - text (str)
            - page_count (int)
            - page_texts (list of dicts with page number, text, and char count)
            - preview (str)
            - truncated (bool)
            - original_char_count (int)
            - final_char_count (int)
            - error_message (str or None)
    """
    try:
        if isinstance(pdf_source, bytes):
            doc = pymupdf.open(stream=pdf_source, filetype="pdf")
        elif isinstance(pdf_source, io.BytesIO):
            doc = pymupdf.open(stream=pdf_source.getvalue(), filetype="pdf")
        elif isinstance(pdf_source, str):
            doc = pymupdf.open(pdf_source)
        else:
            return {
                "is_valid": False,
                "text": "",
                "page_count": 0,
                "page_texts": [],
                "preview": "",
                "truncated": False,
                "original_char_count": 0,
                "final_char_count": 0,
                "error_message": "Unsupported PDF source format."
            }

        page_count = len(doc)
        if page_count == 0:
            return {
                "is_valid": False,
                "text": "",
                "page_count": 0,
                "page_texts": [],
                "preview": "",
                "truncated": False,
                "original_char_count": 0,
                "final_char_count": 0,
                "error_message": "The uploaded PDF has 0 pages or is corrupted."
            }

        extracted_pages: List[Dict[str, Any]] = []
        full_text_parts: List[str] = []
        total_extracted_chars = 0

        for page_num in range(page_count):
            page = doc[page_num]
            page_text = page.get_text("text").strip()
            total_extracted_chars += len(page_text)
            extracted_pages.append({
                "page": page_num + 1,
                "text": page_text,
                "char_count": len(page_text)
            })
            if page_text:
                full_text_parts.append(f"--- [Page {page_num + 1}] ---\n{page_text}")

        doc.close()

        combined_text = "\n\n".join(full_text_parts).strip()

        # Check for scanned or unreadable PDF
        if total_extracted_chars < min_chars:
            return {
                "is_valid": False,
                "text": "",
                "page_count": page_count,
                "page_texts": extracted_pages,
                "preview": "",
                "truncated": False,
                "original_char_count": total_extracted_chars,
                "final_char_count": 0,
                "error_message": (
                    f"Insufficient readable text extracted ({total_extracted_chars} characters). "
                    "The uploaded PDF appears to be a scanned document or contains only images. "
                    "GenQuiz performs direct digital text extraction via PyMuPDF; OCR is not supported. "
                    "Please upload a standard text-based PDF."
                )
            }

        # Check for truncation if content exceeds conservative context limits
        truncated = False
        final_text = combined_text
        if len(combined_text) > max_chars:
            truncated = True
            final_text = combined_text[:max_chars]

        # Preview snippet (first 600 characters)
        preview = combined_text[:600] + ("..." if len(combined_text) > 600 else "")

        return {
            "is_valid": True,
            "text": final_text,
            "page_count": page_count,
            "page_texts": extracted_pages,
            "preview": preview,
            "truncated": truncated,
            "original_char_count": len(combined_text),
            "final_char_count": len(final_text),
            "error_message": None,
            "has_page_numbers": True,
        }

    except Exception as e:
        return {
            "is_valid": False,
            "text": "",
            "page_count": 0,
            "page_texts": [],
            "preview": "",
            "truncated": False,
            "original_char_count": 0,
            "final_char_count": 0,
            "error_message": f"PyMuPDF failed to process PDF: {str(e)}"
        }


# Domain-related terminology mapping for semantic topic expansion
_TOPIC_DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "transformer": ["attention", "self-attention", "multi-head", "encoder", "decoder", "positional encoding", "bert", "gpt", "sequence-to-sequence"],
    "transformers": ["attention", "self-attention", "multi-head", "encoder", "decoder", "positional encoding", "bert", "gpt", "sequence-to-sequence"],
    "attention": ["self-attention", "multi-head", "query", "key", "value", "transformer", "scaled dot-product"],
    "cybercrime": ["cyber", "malware", "phishing", "ransomware", "cybersecurity", "cyberterrorism", "fraud", "hacker", "unauthorized access", "computer crime"],
    "cybersecurity": ["cyber", "malware", "phishing", "ransomware", "cybercrime", "firewall", "encryption", "vulnerability", "intrusion", "threat"],
    "deep learning": ["neural network", "backpropagation", "gradient", "activation function", "weights", "bias", "loss function", "epoch"],
    "neural network": ["deep learning", "perceptron", "backpropagation", "neuron", "layer", "weights", "activation"],
    "diffusion": ["denoising", "score-based", "ddpm", "forward process", "reverse process", "gaussian noise"],
    "reinforcement learning": ["agent", "environment", "reward", "policy", "q-learning", "markov", "action-value"],
    "computer vision": ["convolution", "cnn", "pooling", "image classification", "object detection", "filter"],
    "nlp": ["natural language processing", "tokenizer", "token", "embedding", "corpus", "vocabulary", "language model"],
    "database": ["sql", "relational", "query", "schema", "table", "transaction", "index", "normalization"],
    "lora": ["adapter", "peft", "low-rank", "fine-tuning", "parameter-efficient", "rank", "alpha", "weights"],
    "rag": ["retrieval", "retrieval-augmented", "vector", "embedding", "chunking", "knowledge base", "grounding"],
    "machine learning": ["supervised", "unsupervised", "overfitting", "regularization", "cross-validation", "hyperparameter"],
}

_TOPIC_STOPWORDS = frozenset([
    "about", "the", "and", "for", "with", "from", "in", "on", "of", "to", "a", "an",
    "this", "pdf", "document", "questions", "question", "quiz", "content", "covering",
    "regarding", "topic", "using", "use", "based", "give", "generate", "include", "items"
])


def get_topic_related_terms(topic: str) -> List[str]:
    """
    Extract substantive keywords, stems, and domain synonyms for a requested topic.
    Avoids false mismatches when legitimate synonyms or related technical terms exist.
    """
    cleaned = topic.strip().lower()
    tokens = re.findall(r"\b[a-zA-Z0-9-]+\b", cleaned)
    terms = set()

    for tok in tokens:
        if len(tok) >= 3 and tok not in _TOPIC_STOPWORDS:
            terms.add(tok)
            # Add singular form if plural
            if tok.endswith("s") and len(tok) > 4:
                terms.add(tok[:-1])
            if tok.endswith("es") and len(tok) > 5:
                terms.add(tok[:-2])
            if tok.endswith("ing") and len(tok) > 5:
                terms.add(tok[:-3])

    # Check domain synonyms dictionary
    for key, syn_list in _TOPIC_DOMAIN_SYNONYMS.items():
        if key in cleaned or any(tok in key for tok in tokens if len(tok) >= 4):
            for syn in syn_list:
                terms.add(syn.lower())

    return sorted(list(terms))


def check_topic_in_text(text: str, topic: str) -> Dict[str, Any]:
    """
    Check if a topic (or its related terminology) is present in arbitrary text.
    Returns dict with 'has_match', 'match_count', 'matched_terms', and 'warning'.
    """
    cleaned_topic = topic.strip().lower()
    if cleaned_topic in ["", "general pdf content", "extracted pdf subject", "all"]:
        return {
            "has_match": True,
            "match_count": 0,
            "matched_terms": [],
            "warning": None
        }

    terms = get_topic_related_terms(topic)
    text_lower = text.lower()
    total_matches = 0
    matched_terms = []

    for term in terms:
        cnt = len(re.findall(r"\b" + re.escape(term) + r"\b", text_lower))
        if cnt > 0:
            total_matches += cnt
            matched_terms.append(term)

    if total_matches == 0:
        warning_msg = (
            f"The uploaded document does not appear to contain mentions of '{topic}' "
            "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
            "document text, but may not reflect your desired topic."
        )
        return {
            "has_match": False,
            "match_count": 0,
            "matched_terms": [],
            "warning": warning_msg
        }

    return {
        "has_match": True,
        "match_count": total_matches,
        "matched_terms": matched_terms,
        "warning": None
    }


def is_likely_heading(line: str) -> bool:
    """
    Heuristic heading detector for academic and technical documents.
    Matches numbered sections (e.g. '1. Introduction', '3.2 Multi-Head Attention')
    and short standalone Title Case or UPPERCASE headings without sentence punctuation.
    """
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 80:
        return False
    # Numbered headings: '1. Introduction', '3.2 Attention', 'Section 4 Methods'
    if re.match(r"^(\d+(\.\d+)*\.?|[A-Z]\.|\b(Chapter|Section|Part|Appendix)\s+\w+)\s+[A-Z0-9]", cleaned):
        return True
    # Short title-cased or UPPERCASE lines without sentence terminator
    if not cleaned.endswith((".", ",", ";", ":", "!", "?")):
        if cleaned.isupper() and len(cleaned) >= 3:
            return True
        words = cleaned.split()
        if len(words) <= 8 and sum(1 for w in words if w[0].isupper()) >= len(words) * 0.6:
            return True
    return False


_INLINE_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^.!?;:]{2,77}$")


def split_blocks_at_numbered_headings(block: str) -> List[str]:
    """
    Split a text block at numbered section headings that appear mid-block.
    PyMuPDF often emits a whole page without blank lines, so headings such as
    '4. Positional Encoding' would otherwise be buried inside one passage.
    Only strict numbered headings (no sentence punctuation, <= 80 chars) split.
    """
    lines = block.splitlines()
    parts: List[List[str]] = [[]]
    for ln in lines:
        if parts[-1] and _INLINE_NUMBERED_HEADING.match(ln.strip()):
            parts.append([])
        parts[-1].append(ln)
    return ["\n".join(p).strip() for p in parts if "\n".join(p).strip()]


def filter_running_headers_and_footers(page_texts: Any) -> Any:
    """
    Identifies and removes repeated running headers, footers, and page numbers across pages.
    Preserves true content while cleaning document boundaries.
    Supports Dict[int, List[str]], Dict[int, str], List[Dict[str, Any]], and List[str].
    """
    if not page_texts:
        return page_texts

    input_type = "unknown"
    normalized_pages: List[Tuple[Any, List[str]]] = []

    if isinstance(page_texts, dict):
        if all(isinstance(v, list) for v in page_texts.values()):
            input_type = "dict_of_lists"
            for k, lines in page_texts.items():
                normalized_pages.append((k, [str(ln).strip() for ln in lines if str(ln).strip()]))
        else:
            input_type = "dict_of_texts"
            for k, v in page_texts.items():
                lines = [ln.strip() for ln in str(v).splitlines() if ln.strip()]
                normalized_pages.append((k, lines))
    elif isinstance(page_texts, list):
        if all(isinstance(item, dict) for item in page_texts):
            input_type = "list_of_dicts"
            for item in page_texts:
                lines = [ln.strip() for ln in item.get("text", "").splitlines() if ln.strip()]
                normalized_pages.append((item, lines))
        else:
            input_type = "list_of_texts"
            for i, item in enumerate(page_texts):
                lines = [ln.strip() for ln in str(item).splitlines() if ln.strip()]
                normalized_pages.append((i + 1, lines))
    else:
        return page_texts

    if len(normalized_pages) < 2:
        return page_texts

    # Count edge lines across pages to detect repeated headers / footers
    edge_counts: Dict[str, int] = {}
    for _, lines in normalized_pages:
        if not lines:
            continue
        edge_candidates = set(lines[:2] + lines[-2:])
        for cand in edge_candidates:
            norm = cand.lower().strip()
            # Running headers and footers are typically short lines (< 140 chars)
            if 3 < len(norm) <= 140 and not re.match(r"^\d+$", norm):
                edge_counts[norm] = edge_counts.get(norm, 0) + 1

    threshold = 3 if len(normalized_pages) >= 5 else max(2, len(normalized_pages) // 2)
    repetitive_headers_footers = {k for k, count in edge_counts.items() if count >= threshold}

    def _is_noise_line(ln: str) -> bool:
        cl = ln.strip().lower()
        if not cl:
            return True
        if re.match(r"^(page\s+)?\d+(\s*(of|/)\s*\d+)?$", cl):
            return True
        if cl in repetitive_headers_footers:
            return True
        return False

    if input_type == "dict_of_lists":
        cleaned_dict_lists: Dict[Any, List[str]] = {}
        for key, lines in normalized_pages:
            cleaned_dict_lists[key] = [ln for ln in lines if not _is_noise_line(ln)]
        return cleaned_dict_lists

    elif input_type == "dict_of_texts":
        cleaned_dict_texts: Dict[Any, str] = {}
        for key, lines in normalized_pages:
            cleaned_dict_texts[key] = "\n".join(ln for ln in lines if not _is_noise_line(ln)).strip()
        return cleaned_dict_texts

    elif input_type == "list_of_dicts":
        cleaned_list_dicts: List[Dict[str, Any]] = []
        for orig_item, lines in normalized_pages:
            filtered_text = "\n".join(ln for ln in lines if not _is_noise_line(ln)).strip()
            item_copy = dict(orig_item)
            item_copy["text"] = filtered_text
            item_copy["char_count"] = len(filtered_text)
            cleaned_list_dicts.append(item_copy)
        return cleaned_list_dicts

    elif input_type == "list_of_texts":
        cleaned_list_texts: List[str] = []
        for _, lines in normalized_pages:
            cleaned_list_texts.append("\n".join(ln for ln in lines if not _is_noise_line(ln)).strip())
        return cleaned_list_texts

    return page_texts


def is_title_or_metadata_passage(text: str, page_num: Optional[int] = None) -> bool:
    """
    Returns True if the text represents a slide title, lecture cover metadata,
    instructor/author attribution, or lacks substantive educational content.
    """
    if not text:
        return True
    clean = text.strip()

    # 1. Slide author/instructor attribution lines or headers
    if len(clean) < 120 and re.search(r"\b(?:dr|prof|professor|doctor|instructor|lecturer)\b", clean, re.IGNORECASE):
        words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", clean) if w.lower() not in {"the", "and", "for", "with"}]
        if len(words) < 15:
            return True

    # 2. Page 1 or 2 cover slide patterns (title + author name, university/course metadata)
    if page_num in (1, 2) and len(clean) < 180:
        if re.search(r"\b(?:dr|prof|professor|department\s+of|university|course\s+code|lecture\s+\d+|semester)\b", clean, re.IGNORECASE):
            words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", clean) if w.lower() not in {"the", "and", "for", "with"}]
            if len(words) < 20:
                return True

    # 3. Copyright, rights reservation, publisher legal disclaimers, or ISBN lines
    if re.search(r"\b(?:copyright|\(c\)|©|all\s+rights\s+reserved|published\s+by|isbn[:\s]|do\s+not\s+distribute|reproduced\s+without\s+permission)\b", clean, re.IGNORECASE):
        words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", clean) if w.lower() not in {"the", "and", "for", "with"}]
        if len(words) < 30:
            return True

    # 4. Structural titles/tables of contents without sentences
    if re.search(r"^(?:table\s+of\s+contents|agenda|course\s+overview|outline|syllabus|references)\s*$", clean, re.IGNORECASE):
        return True

    # 4. Very short stubs (< 35 characters) that are not full sentences
    if len(clean) < 35 and not clean.endswith((".", "!", "?")):
        return True

    return False


def segment_document_into_passages(
    page_texts: Any,
    target_passage_min_chars: int = 150,
    target_passage_max_chars: int = 1200,
    has_page_numbers: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    Splits document pages into semantically coherent passages.
    Preserves page numbers, tracks active section headings, and ensures
    sentences are never chopped in half.
    """
    if not page_texts:
        return []

    doc_has_pages = True
    if has_page_numbers is not None:
        doc_has_pages = bool(has_page_numbers)
    elif isinstance(page_texts, dict) and "has_page_numbers" in page_texts:
        doc_has_pages = bool(page_texts["has_page_numbers"])
    elif isinstance(page_texts, str):
        doc_has_pages = False

    # Handle document dict if passed directly
    if isinstance(page_texts, dict):
        if "page_texts" in page_texts:
            raw_input = page_texts["page_texts"]
        else:
            raw_input = page_texts
    else:
        raw_input = page_texts

    # Normalize into List[Dict[str, Any]]
    normalized_pages: List[Dict[str, Any]] = []
    if isinstance(raw_input, dict):
        for k, v in raw_input.items():
            try:
                p_num = int(k)
            except (ValueError, TypeError):
                p_num = 1
            if isinstance(v, list):
                text_val = "\n".join(str(ln) for ln in v)
            else:
                text_val = str(v)
            normalized_pages.append({"page": p_num if doc_has_pages else None, "text": text_val})
        if doc_has_pages:
            normalized_pages.sort(key=lambda x: x["page"] if x["page"] is not None else 0)
    elif isinstance(raw_input, list):
        for i, item in enumerate(raw_input, 1):
            if isinstance(item, dict):
                normalized_pages.append({
                    "page": item.get("page", i) if doc_has_pages else None,
                    "text": item.get("text", ""),
                    "doc_name": item.get("doc_name"),
                    "doc_id": item.get("doc_id"),
                    "doc_index": item.get("doc_index"),
                })
            else:
                normalized_pages.append({
                    "page": i if doc_has_pages else None,
                    "text": str(item)
                })
    elif isinstance(raw_input, str):
        normalized_pages.append({"page": 1 if doc_has_pages else None, "text": raw_input})
    else:
        return []

    cleaned_pages = filter_running_headers_and_footers(normalized_pages)
    passages: List[Dict[str, Any]] = []
    p_counter = 1

    for p in cleaned_pages:
        page_num = p.get("page") if doc_has_pages else None
        doc_name = p.get("doc_name")
        doc_id = p.get("doc_id")
        doc_index = p.get("doc_index")
        raw_text = p.get("text", "").strip()
        if not raw_text:
            continue

        def _make_passage(txt: str, heading: str) -> Optional[Dict[str, Any]]:
            nonlocal p_counter
            if not txt or not txt.strip():
                return None
            # Filter non-substantive title slides, author stubs, and empty metadata
            if is_title_or_metadata_passage(txt, page_num):
                return None
            doc_prefix = f"d{doc_index}_" if doc_index else ""
            pid = f"{doc_prefix}p{page_num}_s{p_counter}" if page_num is not None else f"{doc_prefix}s{p_counter}"
            item = {
                "passage_id": pid,
                "page": page_num,
                "has_page_number": page_num is not None,
                "section": heading,
                "section_heading": heading,
                "text": txt.strip(),
                "char_count": len(txt.strip()),
                "doc_name": doc_name,
                "document_id": doc_id,
            }
            p_counter += 1
            return item

        def _add_passage(txt: str, heading: str) -> None:
            p_item = _make_passage(txt, heading)
            if p_item is not None:
                passages.append(p_item)

        current_heading = "General Overview"
        buffer_paragraphs: List[str] = []

        # Split page into raw paragraph blocks, then at inline numbered headings
        raw_paras = [
            sub
            for b in re.split(r"\n\s*\n", raw_text) if b.strip()
            for sub in split_blocks_at_numbered_headings(b.strip())
        ]

        for para in raw_paras:
            para_lines = para.splitlines()
            if para_lines and is_likely_heading(para_lines[0]):
                heading_line = para_lines[0].strip()
                content_lines = para_lines[1:]
                # Flush previous buffered content under previous heading
                if buffer_paragraphs:
                    combined = " ".join(buffer_paragraphs)
                    _add_passage(combined, current_heading)
                    buffer_paragraphs = []
                current_heading = heading_line
                para = "\n".join(content_lines).strip()
                if not para:
                    continue

            # If paragraph fits within target range
            if len(para) <= target_passage_max_chars:
                if len(para) < target_passage_min_chars and buffer_paragraphs:
                    buffer_paragraphs.append(para)
                else:
                    if buffer_paragraphs:
                        combined = " ".join(buffer_paragraphs)
                        _add_passage(combined, current_heading)
                        buffer_paragraphs = []
                    if len(para) < target_passage_min_chars:
                        buffer_paragraphs.append(para)
                    else:
                        _add_passage(para, current_heading)
            else:
                if buffer_paragraphs:
                    combined = " ".join(buffer_paragraphs)
                    _add_passage(combined, current_heading)
                    buffer_paragraphs = []

                # Split large paragraph at clean sentence boundaries
                sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para)
                cur_chunk: List[str] = []
                cur_len = 0
                for s in sentences:
                    s_clean = s.strip()
                    if not s_clean:
                        continue
                    if cur_len + len(s_clean) > target_passage_max_chars and cur_chunk:
                        chunk_text = " ".join(cur_chunk)
                        _add_passage(chunk_text, current_heading)
                        cur_chunk = [s_clean]
                        cur_len = len(s_clean)
                    else:
                        cur_chunk.append(s_clean)
                        cur_len += len(s_clean) + 1

                if cur_chunk:
                    chunk_text = " ".join(cur_chunk)
                    _add_passage(chunk_text, current_heading)

        if buffer_paragraphs:
            combined = " ".join(buffer_paragraphs)
            _add_passage(combined, current_heading)

    return passages


def extract_subtopics(topic_str: str) -> List[str]:
    """Extract individual conceptual topics from compound topic instructions."""
    if not topic_str:
        return []
    cleaned = topic_str.strip()
    if cleaned.lower() in ["", "general pdf content", "extracted pdf subject", "all"]:
        return []
    parts = re.split(r",|\b(?:and|with|versus|vs|including)\b|&|;", cleaned, flags=re.IGNORECASE)
    subtopics = []
    for p in parts:
        pt = p.strip()
        if len(pt) >= 3 and pt.lower() not in _TOPIC_STOPWORDS:
            subtopics.append(pt)
    return subtopics or [cleaned]


def calculate_bm25_scores(
    passages: List[Dict[str, Any]],
    query_terms: List[str],
    k1: float = 1.5,
    b: float = 0.75,
    phrase_weight: float = 1.5,
) -> List[float]:
    """
    Computes BM25 relevance scores for all passages against query terms.
    Incorporates IDF, document length normalization, and n-gram phrase-aware matching
    for multi-word technical concepts (e.g. 'positional encoding', 'gradient descent').
    """
    if not passages or not query_terms:
        return [0.0] * len(passages)

    num_docs = len(passages)
    doc_word_counts = []
    doc_tokens_list = []

    for p in passages:
        tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9-]+\b", p.get("text", ""))]
        doc_tokens_list.append(tokens)
        doc_word_counts.append(len(tokens))

    avgdl = (sum(doc_word_counts) / num_docs) if num_docs > 0 else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    # Parse and normalize query terms into token sequences
    parsed_terms: List[Tuple[str, List[str], bool]] = []
    seen_terms: Set[str] = set()
    for qt in query_terms:
        norm_qt = qt.strip().lower()
        if not norm_qt or norm_qt in seen_terms:
            continue
        seen_terms.add(norm_qt)
        q_toks = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9-]+\b", norm_qt) if t]
        if q_toks:
            parsed_terms.append((norm_qt, q_toks, len(q_toks) > 1))

    if not parsed_terms:
        return [0.0] * len(passages)

    def _count_phrase(doc_toks: List[str], p_toks: List[str]) -> int:
        p_len = len(p_toks)
        if p_len == 1:
            return doc_toks.count(p_toks[0])
        if p_len > len(doc_toks):
            return 0
        cnt = 0
        i = 0
        while i <= len(doc_toks) - p_len:
            if doc_toks[i : i + p_len] == p_toks:
                cnt += 1
                i += p_len  # Non-overlapping occurrences
            else:
                i += 1
        return cnt

    # Pre-calculate term frequencies per passage
    doc_term_tfs: List[Dict[str, int]] = []
    for doc_toks in doc_tokens_list:
        tf_dict: Dict[str, int] = {}
        for orig_term, p_toks, _ in parsed_terms:
            tf_dict[orig_term] = _count_phrase(doc_toks, p_toks)
        doc_term_tfs.append(tf_dict)

    # Document frequency (DF) per query term
    df_counts: Dict[str, int] = {}
    for orig_term, _, _ in parsed_terms:
        df_counts[orig_term] = sum(1 for tfs in doc_term_tfs if tfs.get(orig_term, 0) > 0)

    # Compute BM25 scores with phrase weighting
    scores: List[float] = []
    for tfs, doc_len in zip(doc_term_tfs, doc_word_counts):
        score = 0.0
        for orig_term, _, is_phrase in parsed_terms:
            tf = tfs.get(orig_term, 0)
            if tf > 0:
                n_q = df_counts.get(orig_term, 0)
                idf = math.log(1.0 + (num_docs - n_q + 0.5) / (n_q + 0.5))
                num = tf * (k1 + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
                weight = phrase_weight if is_phrase else 1.0
                score += weight * idf * (num / denom)
        scores.append(score)

    return scores


def score_passage_relevance(
    passage: Dict[str, Any],
    query_terms: Union[List[str], float],
    bm25_score: Union[float, List[str]] = 0.0,
    qtype: Optional[str] = None,
    difficulty: Optional[str] = None,
) -> float:
    """
    Combines BM25 with document structure, section alignment, content density,
    and pedagogical suitability for the requested question type.
    """
    if isinstance(query_terms, (int, float)) and isinstance(bm25_score, list):
        actual_bm25 = float(query_terms)
        actual_terms = bm25_score
    else:
        actual_bm25 = float(bm25_score) if isinstance(bm25_score, (int, float)) else 0.0
        actual_terms = query_terms if isinstance(query_terms, list) else []

    if actual_bm25 <= 0.0:
        return 0.0

    score = actual_bm25
    p_text = passage["text"].lower()
    p_sec = (passage.get("section") or passage.get("section_heading") or "").lower()

    # 1. Heading Alignment Multiplier
    for term in actual_terms:
        if term.lower() in p_sec:
            score *= 1.75
            break

    # 2. Information Density / Substantive Word Ratio
    words = re.findall(r"\b[a-zA-Z]{3,}\b", p_text)
    total_tokens = len(p_text.split())
    if total_tokens > 0:
        content_ratio = len(words) / total_tokens
        if content_ratio >= 0.6:
            score *= 1.15
        elif content_ratio < 0.3:
            score *= 0.5

    # 3. Pedagogical Suitability Alignment
    if qtype == "MCQ":
        mcq_markers = ["however", "unlike", "whereas", "differ", "feature", "type", "category", "in contrast"]
        if any(m in p_text for m in mcq_markers):
            score *= 1.2
    elif qtype == "True/False":
        tf_markers = ["always", "never", "strictly", "defined as", "requires", "cannot", "must"]
        if any(m in p_text for m in tf_markers):
            score *= 1.2
    elif qtype == "Short Answer":
        sa_markers = ["refers to", "defined as", "known as", "means", "formula", "represents"]
        if any(m in p_text for m in sa_markers):
            score *= 1.25

    return score


def compute_jaccard_similarity(text1: str, text2: str) -> float:
    """Compute Jaccard token overlap between two passage texts."""
    w1 = set(re.findall(r"\b[a-zA-Z]{3,}\b", text1.lower()))
    w2 = set(re.findall(r"\b[a-zA-Z]{3,}\b", text2.lower()))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


def select_diverse_passages_mmr(
    passages: List[Dict[str, Any]],
    max_chars: Any = 15000,
    max_passages: int = 15,
    lambda_param: float = 0.65,
    char_limit: Optional[int] = None,
    relevance_scores: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) passage selection.
    Balances topic relevance against passage diversity, penalizing redundant or
    near-duplicate passages and encouraging complementary cross-section coverage.
    """
    if isinstance(max_chars, list):
        for p, sc in zip(passages, max_chars):
            p["relevance_score"] = float(sc)
        effective_max_chars = char_limit if char_limit is not None else 15000
    else:
        effective_max_chars = char_limit if char_limit is not None else int(max_chars)

    if relevance_scores is not None:
        for p, sc in zip(passages, relevance_scores):
            p["relevance_score"] = float(sc)

    candidates = [p for p in passages if p.get("relevance_score", 0.0) > 0.0]
    if not candidates:
        candidates = list(passages)

    if not candidates:
        return []

    max_score = max(p.get("relevance_score", 1.0) for p in candidates) or 1.0
    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    accumulated_chars = 0

    while len(selected) < max_passages and len(selected) < len(candidates):
        best_candidate = None
        best_mmr_score = -float("inf")

        for cand in candidates:
            c_id = cand.get("passage_id") or str(id(cand))
            if c_id in selected_ids:
                continue

            norm_score = cand.get("relevance_score", 0.0) / max_score

            if not selected:
                mmr_score = norm_score
            else:
                max_sim = max(
                    compute_jaccard_similarity(cand["text"], s["text"])
                    for s in selected
                )
                section_penalty = 0.0
                cand_sec = cand.get("section") or cand.get("section_heading", "")
                cand_doc = cand.get("doc_name")
                if any(
                    cand.get("page") == s.get("page")
                    and cand_sec == (s.get("section") or s.get("section_heading", ""))
                    and cand.get("doc_name") == s.get("doc_name")
                    for s in selected
                ):
                    section_penalty = 0.15

                doc_diversity_bonus = 0.0
                if cand_doc and not any(s.get("doc_name") == cand_doc for s in selected):
                    doc_diversity_bonus = 0.08

                mmr_score = (lambda_param * norm_score) - ((1.0 - lambda_param) * max_sim) - section_penalty + doc_diversity_bonus

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_candidate = cand

        if best_candidate is None:
            break

        cand_len = len(best_candidate["text"])
        if accumulated_chars + cand_len > effective_max_chars and selected:
            break

        selected.append(best_candidate)
        selected_ids.add(best_candidate.get("passage_id") or str(id(best_candidate)))
        accumulated_chars += cand_len

    return selected


def assemble_prioritized_context(
    selected_passages: List[Dict[str, Any]],
    max_chars: int = 15000,
    char_limit: Optional[int] = None,
) -> str:
    """
    Formats selected passages into a structured context string with explicit
    source page and section traceability markers.
    """
    effective_limit = char_limit if char_limit is not None else max_chars
    parts = []
    total_len = 0

    for p in selected_passages:
        txt = p.get("text", "").strip()
        if not txt or is_title_or_metadata_passage(txt, p.get("page")):
            continue
        sec = p.get("section") or p.get("section_heading", "General")
        page = p.get("page")
        doc_name = p.get("doc_name")
        if doc_name and page is not None:
            header = f"=== [Source: Document: {doc_name} | Page {page} | Section: {sec}] ==="
        elif doc_name:
            header = f"=== [Source: Document: {doc_name} | Section: {sec}] ==="
        elif page is not None:
            header = f"=== [Source: Page {page} | Section: {sec}] ==="
        else:
            if sec and sec.strip().lower() not in {"general", "general overview", "context"}:
                header = f"=== [Source: Section: {sec}] ==="
            else:
                header = "=== [Source: Context] ==="
        block = f"{header}\n{p['text']}"
        if total_len + len(block) + 2 <= effective_limit:
            parts.append(block)
            total_len += len(block) + 2
        else:
            rem = effective_limit - total_len - len(header) - 3
            if rem > 80:
                truncated_text = p["text"][:rem]
                last_period = max(
                    truncated_text.rfind("."),
                    truncated_text.rfind("?"),
                    truncated_text.rfind("!"),
                )
                if last_period > 40:
                    truncated_text = truncated_text[: last_period + 1]
                parts.append(f"{header}\n{truncated_text}")
            break

    return "\n\n".join(parts).strip()


def analyze_topic_coverage(
    passages: List[Dict[str, Any]],
    topic_str: str,
) -> Dict[str, Any]:
    """
    Analyzes document coverage for all requested topics and subtopics.
    Identifies topics with sufficient source material and flags uncovered topics.
    """
    subtopics = extract_subtopics(topic_str)
    if not subtopics:
        return {
            "has_match": True,
            "has_full_coverage": True,
            "match_count": 0,
            "covered_topics": [],
            "missing_topics": [],
            "coverage_breakdown": {},
            "warning": None,
        }

    covered_topics = []
    missing_topics = []
    coverage_breakdown = {}
    total_matches = 0

    for sub in subtopics:
        terms = get_topic_related_terms(sub)
        sub_matches = 0
        matching_pages = set()

        for p in passages:
            p_text_lower = p["text"].lower()
            for t in terms:
                cnt = len(re.findall(r"\b" + re.escape(t) + r"\b", p_text_lower))
                if cnt > 0:
                    sub_matches += cnt
                    if p.get("page") is not None:
                        matching_pages.add(p["page"])

        coverage_breakdown[sub] = {
            "match_count": sub_matches,
            "matching_pages": sorted(list(matching_pages)),
            "status": "STRONG" if sub_matches >= 3 else ("MODERATE" if sub_matches > 0 else "INSUFFICIENT"),
        }
        total_matches += sub_matches

        if sub_matches > 0:
            covered_topics.append(sub)
        else:
            missing_topics.append(sub)

    if total_matches == 0:
        warning_msg = (
            f"The uploaded document does not appear to contain mentions of '{topic_str}' "
            "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
            "document text, but may not reflect your desired topic."
        )
        return {
            "has_match": False,
            "has_full_coverage": False,
            "match_count": 0,
            "covered_topics": [],
            "missing_topics": subtopics,
            "coverage_breakdown": coverage_breakdown,
            "warning": warning_msg,
        }

    warning_msg = None
    if missing_topics:
        covered_str = ", ".join(f"'{c}'" for c in covered_topics)
        missing_str = ", ".join(f"'{m}'" for m in missing_topics)
        warning_msg = (
            f"Topic Coverage Notice: Document provides source material for {covered_str}, "
            f"but lacks coverage for {missing_str}. Questions will focus on verified topics."
        )

    return {
        "has_match": True,
        "has_full_coverage": len(missing_topics) == 0,
        "match_count": total_matches,
        "covered_topics": covered_topics,
        "missing_topics": missing_topics,
        "coverage_breakdown": coverage_breakdown,
        "warning": warning_msg,
    }


def prioritize_topic_passages(
    pdf_result: Dict[str, Any],
    topic: str,
    max_chars: int = 15000,
    qtype: Optional[str] = None,
    difficulty: Optional[str] = None,
    char_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Intelligent PDF context selection pipeline:
    1. Segments document into coherent passages with page and section metadata.
    2. Filters running headers, footers, and page numbers.
    3. Multi-factor relevance scoring (BM25 + heading bonus + density + pedagogical fit).
    4. Evaluates topic coverage and detects missing subtopics.
    5. Applies Maximal Marginal Relevance (MMR) for diversity and deduplication.
    6. Assembles prioritized context respecting character/token budget with full source traceability.
    """
    effective_limit = char_limit if char_limit is not None else max_chars

    # Handle missing or empty pdf_result
    if not pdf_result:
        return {
            "prioritized_text": "",
            "has_topic_match": False,
            "match_count": 0,
            "matched_pages": [],
            "warning": (
                f"The uploaded document does not appear to contain mentions of '{topic}' "
                "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
                "document text, but may not reflect your desired topic."
            ),
            "passages": [],
            "selected_sections": [],
            "topic_coverage": {},
            "missing_topics": [topic] if topic else [],
        }

    if pdf_result.get("is_valid") is False:
        return {
            "prioritized_text": pdf_result.get("text", ""),
            "has_topic_match": False,
            "match_count": 0,
            "matched_pages": [],
            "warning": (
                f"The uploaded document does not appear to contain mentions of '{topic}' "
                "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
                "document text, but may not reflect your desired topic."
            ),
            "passages": [],
            "selected_sections": [],
            "topic_coverage": {},
            "missing_topics": [topic] if topic else [],
        }

    raw_pages = pdf_result.get("page_texts")
    if not raw_pages and pdf_result.get("text"):
        raw_pages = [{"page": 1, "text": pdf_result["text"]}]

    if not raw_pages:
        return {
            "prioritized_text": pdf_result.get("text", ""),
            "has_topic_match": False,
            "match_count": 0,
            "matched_pages": [],
            "warning": (
                f"The uploaded document does not appear to contain mentions of '{topic}' "
                "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
                "document text, but may not reflect your desired topic."
            ),
            "passages": [],
            "selected_sections": [],
            "topic_coverage": {},
            "missing_topics": [topic] if topic else [],
        }

    has_page_nums = pdf_result.get("has_page_numbers")
    passages = segment_document_into_passages(raw_pages, has_page_numbers=has_page_nums)
    if passages:
        passages = [
            p for p in passages
            if p.get("text") and not is_title_or_metadata_passage(p["text"], p.get("page"))
        ]
    if not passages or not any(p.get("text", "").strip() for p in passages):
        return {
            "prioritized_text": pdf_result.get("text", ""),
            "has_topic_match": False,
            "match_count": 0,
            "matched_pages": [],
            "warning": (
                f"The uploaded document does not appear to contain mentions of '{topic}' "
                "(0 keyword matches found across all pages). Questions will be grounded strictly in the available "
                "document text, but may not reflect your desired topic."
            ),
            "passages": [],
            "selected_sections": [],
            "topic_coverage": {},
            "missing_topics": [topic] if topic else [],
        }

    cleaned_topic = topic.strip().lower()

    # Handle generic or unspecified topic
    if cleaned_topic in ["", "general pdf content", "extracted pdf subject", "all"]:
        for p in passages:
            p["relevance_score"] = 1.0
        selected = select_diverse_passages_mmr(passages, max_chars=effective_limit)
        formatted_context = assemble_prioritized_context(selected, max_chars=effective_limit)
        unique_pages = list(dict.fromkeys(p["page"] for p in selected if p.get("page") is not None))
        unique_sections = list(dict.fromkeys((p.get("section") or p.get("section_heading", "General")) for p in selected))
        return {
            "prioritized_text": formatted_context,
            "has_topic_match": True,
            "match_count": 0,
            "matched_pages": unique_pages,
            "warning": None,
            "passages": selected,
            "selected_sections": unique_sections,
            "topic_coverage": {},
            "missing_topics": [],
        }

    # Analyze multi-topic coverage
    coverage_result = analyze_topic_coverage(passages, topic)
    if not coverage_result["has_match"]:
        return {
            "prioritized_text": pdf_result.get("text", ""),
            "has_topic_match": False,
            "match_count": 0,
            "matched_pages": [],
            "warning": coverage_result["warning"],
            "passages": [],
            "selected_sections": [],
            "topic_coverage": coverage_result["coverage_breakdown"],
            "missing_topics": coverage_result["missing_topics"],
        }

    # Extract all relevant query terms and stems
    query_terms = get_topic_related_terms(topic)

    # Compute BM25 relevance scores
    bm25_scores = calculate_bm25_scores(passages, query_terms)

    # Apply multi-factor adjustments (heading bonus, density, pedagogical fit)
    for p, bm_score in zip(passages, bm25_scores):
        p["relevance_score"] = score_passage_relevance(
            p, query_terms, bm_score, qtype=qtype, difficulty=difficulty
        )

    # Calculate page-level relevance to rank matched_pages correctly
    best_per_page: Dict[Any, float] = {}
    for p in passages:
        pg = p.get("page")
        if pg is not None:
            best_per_page[pg] = max(best_per_page.get(pg, 0.0), p.get("relevance_score", 0.0))

    ranked_page_nums = [pg for pg, sc in sorted(best_per_page.items(), key=lambda x: x[1], reverse=True) if sc > 0.0]

    # Diversity-aware MMR selection
    selected_passages = select_diverse_passages_mmr(passages, max_chars=effective_limit)
    prioritized_text = assemble_prioritized_context(selected_passages, max_chars=effective_limit)
    selected_sections = list(dict.fromkeys((p.get("section") or p.get("section_heading", "General")) for p in selected_passages if (p.get("section") or p.get("section_heading"))))

    return {
        "prioritized_text": prioritized_text,
        "has_topic_match": True,
        "match_count": coverage_result["match_count"],
        "matched_pages": ranked_page_nums,
        "warning": coverage_result["warning"],
        "passages": selected_passages,
        "selected_sections": selected_sections,
        "topic_coverage": coverage_result["coverage_breakdown"],
        "missing_topics": coverage_result["missing_topics"],
    }
