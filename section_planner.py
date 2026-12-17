"""
section_planner.py - Section-Aware Question Capacity Estimation and Multi-Passage Allocation.

Ensures large-assessment generation (e.g. 30, 50, 100 questions):
1. Distributes questions across distinct, substantive sections/pages rather than over-sampling a single excerpt.
2. Estimates realistic factual question capacity based on informative character density (~1 question per 350 chars).
3. Filters low-information boilerplate sections (e.g. Table of Contents, Acknowledgements, Title Page).
4. Generates focused, dedicated context slices for each batch with verifiable source provenance markers.
5. Provides honest capacity warnings when a narrowly requested topic cannot support the requested count.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple


# Sections that contain metadata, structural outlines, or acknowledgements rather than testable curriculum content
LOW_INFO_SECTIONS: frozenset[str] = frozenset([
    "table of contents",
    "table of figures",
    "acknowledgement",
    "acknowledgements",
    "acknowledgments",
    "softwarica",
    "title page",
    "cover page",
    "preface",
    "declarations",
])

# Thresholds for question capacity estimation
MIN_CHARS_FOR_QUESTION: int = 150
CHARS_PER_GROUNDED_QUESTION: int = 350
MAX_QUESTIONS_PER_BATCH: int = 20
MAX_CLUSTER_CONTEXT_CHARS: int = 8500


def clean_section_title(title: Optional[str]) -> str:
    """Normalize and clean a section heading for comparison and display."""
    if not title:
        return "General Overview"
    t = str(title).strip()
    t = re.sub(r"^(?:section|chapter|part)\s+[0-9IVXLCDM.]*[:.]?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^[0-9]+(?:\.[0-9]+)*[:.]?\s*", "", t)
    t = re.sub(r"^[:\-–—]\s*", "", t)
    return t.strip() or "General Overview"


def is_low_info_section(title: Optional[str]) -> bool:
    """Determine whether a section heading corresponds to non-curriculum boilerplate."""
    norm = clean_section_title(title).lower()
    return any(boilerplate in norm for boilerplate in LOW_INFO_SECTIONS)


def estimate_section_capacity(chars: int, is_low_info: bool = False) -> int:
    """
    Estimate how many distinct, non-repetitive, factually grounded questions
    a text segment of the given character length can realistically support.
    """
    if is_low_info or chars < MIN_CHARS_FOR_QUESTION:
        return 0
    return max(1, chars // CHARS_PER_GROUNDED_QUESTION)


def format_passage_context(passages: List[Dict[str, Any]]) -> str:
    """
    Assembles a list of passage objects into an authoritative LLM context string
    with standard verifiable source markers.
    """
    parts: List[str] = []
    for p in passages:
        p_num = p.get("page")
        sec = p.get("section") or p.get("section_heading") or "General Overview"
        txt = p.get("text", "").strip()
        if not txt:
            continue
        if p_num is not None:
            header = f"=== [Source: Page {p_num} | Section: {sec}] ==="
        else:
            header = f"=== [Source: Section: {sec}] ==="
        parts.append(f"{header}\n{txt}")
    return "\n\n".join(parts)


def build_section_clusters(
    passages: List[Dict[str, Any]],
    target_topic: Optional[str] = None,
    max_cluster_chars: int = MAX_CLUSTER_CONTEXT_CHARS,
) -> List[Dict[str, Any]]:
    """
    Partitions document passages into balanced, content-rich clusters.
    Each cluster spans a coherent group of sections or page ranges.
    """
    if not passages:
        return []

    # Filter by target topic if a specific topic was requested
    filtered_passages = passages
    is_specific_topic = bool(
        target_topic
        and target_topic.strip()
        and target_topic.strip().lower() not in {"general", "general pdf content", "extracted pdf subject", "all"}
    )

    if is_specific_topic:
        norm_target = target_topic.lower().strip()
        topic_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", norm_target))
        matched: List[Dict[str, Any]] = []
        for p in passages:
            sec_clean = clean_section_title(p.get("section")).lower()
            p_text = p.get("text", "").lower()
            # Match on section title or text keyword overlap
            if norm_target in sec_clean or sec_clean in norm_target:
                matched.append(p)
            elif topic_words and any(w in p_text for w in topic_words):
                matched.append(p)
        if matched:
            filtered_passages = matched

    # Assemble passages into balanced clusters
    clusters: List[Dict[str, Any]] = []
    cur_passages: List[Dict[str, Any]] = []
    cur_chars = 0

    for p in filtered_passages:
        sec = p.get("section") or "General Overview"
        # Skip low-info sections unless the specific topic explicitly targets them
        if not is_specific_topic and is_low_info_section(sec):
            continue

        p_len = p.get("char_count", len(p.get("text", "")))
        if cur_chars + p_len > max_cluster_chars and cur_passages:
            # Finalize current cluster
            cl_pages = sorted(list(set(item.get("page") for item in cur_passages if item.get("page") is not None)))
            cl_sections = sorted(list(set(clean_section_title(item.get("section")) for item in cur_passages if item.get("section"))))
            clusters.append({
                "cluster_index": len(clusters) + 1,
                "passages": cur_passages,
                "char_count": cur_chars,
                "pages": cl_pages,
                "sections": cl_sections,
                "capacity": estimate_section_capacity(cur_chars),
                "context_text": format_passage_context(cur_passages),
            })
            cur_passages = [p]
            cur_chars = p_len
        else:
            cur_passages.append(p)
            cur_chars += p_len

    if cur_passages:
        cl_pages = sorted(list(set(item.get("page") for item in cur_passages if item.get("page") is not None)))
        cl_sections = sorted(list(set(clean_section_title(item.get("section")) for item in cur_passages if item.get("section"))))
        clusters.append({
            "cluster_index": len(clusters) + 1,
            "passages": cur_passages,
            "char_count": cur_chars,
            "pages": cl_pages,
            "sections": cl_sections,
            "capacity": estimate_section_capacity(cur_chars),
            "context_text": format_passage_context(cur_passages),
        })

    return clusters


def plan_section_batches(
    clusters: List[Dict[str, Any]],
    target_count: int,
    type_counts: Dict[str, int],
    target_types: List[str],
    max_batch_size: int = MAX_QUESTIONS_PER_BATCH,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Distributes target_count questions across clusters proportionally to their capacity.
    Ensures question types (MCQ, True/False, Short Answer) are evenly interleaved.

    Returns:
        (batch_plans, summary_meta)
    """
    if not clusters or target_count <= 0:
        return [], {"total_allocated": 0, "total_capacity": 0, "is_capacity_constrained": False}

    total_capacity = sum(c.get("capacity", 1) for c in clusters)
    is_capacity_constrained = total_capacity < target_count

    # Determine per-cluster target question counts
    cluster_allocations: List[int] = []
    remaining = target_count

    for c in clusters:
        cap = c.get("capacity", 1)
        if total_capacity > 0:
            share = int(round(target_count * (cap / total_capacity)))
        else:
            share = target_count // len(clusters)
        alloc = max(1, min(share, remaining)) if remaining > 0 else 0
        cluster_allocations.append(alloc)
        remaining -= alloc

    # Distribute any rounding remainder
    if remaining > 0:
        for i in range(len(cluster_allocations)):
            if remaining <= 0:
                break
            cluster_allocations[i] += 1
            remaining -= 1

    # Distribute question types across all items
    fallback_types = target_types or ["MCQ"]
    all_item_types: List[str] = []
    if type_counts:
        pools = {qt: cnt for qt, cnt in type_counts.items() if cnt > 0}
        while len(all_item_types) < target_count and any(cnt > 0 for cnt in pools.values()):
            for qt in list(pools.keys()):
                if pools[qt] > 0 and len(all_item_types) < target_count:
                    all_item_types.append(qt)
                    pools[qt] -= 1
    t_idx = 0
    while len(all_item_types) < target_count:
        all_item_types.append(fallback_types[t_idx % len(fallback_types)])
        t_idx += 1
    all_item_types = all_item_types[:target_count]

    # Assemble batch plans: split clusters whose allocation exceeds max_batch_size
    batch_plans: List[Dict[str, Any]] = []
    type_pointer = 0

    for c_idx, (cluster, alloc_cnt) in enumerate(zip(clusters, cluster_allocations), 1):
        if alloc_cnt <= 0:
            continue

        # If a single cluster was allocated more than max_batch_size, slice it
        start = 0
        while start < alloc_cnt:
            sub_cnt = min(max_batch_size, alloc_cnt - start)
            sub_types = all_item_types[type_pointer : type_pointer + sub_cnt]
            type_pointer += sub_cnt

            sub_type_counts: Dict[str, int] = {}
            for t in sub_types:
                sub_type_counts[t] = sub_type_counts.get(t, 0) + 1

            batch_plans.append({
                "batch_index": len(batch_plans) + 1,
                "cluster_index": c_idx,
                "count": sub_cnt,
                "type_counts": sub_type_counts,
                "target_types": list(sub_type_counts.keys()),
                "context_text": cluster["context_text"],
                "pages": cluster.get("pages", []),
                "sections": cluster.get("sections", []),
            })
            start += sub_cnt

    summary_meta = {
        "total_allocated": sum(b["count"] for b in batch_plans),
        "total_capacity": total_capacity,
        "cluster_count": len(clusters),
        "batch_count": len(batch_plans),
        "is_capacity_constrained": is_capacity_constrained,
    }

    return batch_plans, summary_meta
