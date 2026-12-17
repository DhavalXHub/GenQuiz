"""
services/document_service.py — Bridge between FastAPI and the existing GenQuiz
pdf_processor.py / diagnostic.py modules.

NO algorithm is duplicated here. All heavy lifting is delegated to the existing
Python modules in the project root (D:\\GenQuiz). This service adds:
- Document fingerprinting and de-duplication via SQLite.
- File persistence to data/uploads/.
- Topic extraction bridged to diagnostic.extract_document_topics().
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# ── Make the existing project root importable ─────────────────────────────────
_project_root = Path(__file__).resolve().parents[3]  # services/ -> app/ -> backend/ -> D:\GenQuiz
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Existing GenQuiz modules (unchanged)
from pdf_processor import extract_text_from_pdf  # noqa: E402
from diagnostic import extract_document_topics   # noqa: E402

from ..models import Document
from ..schemas.document import TopicInfo


def _sha256(data: bytes) -> str:
    """Returns the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _safe_topics(pdf_data: Dict[str, Any]) -> List[TopicInfo]:
    """
    Calls extract_document_topics() and converts the result to TopicInfo objects.
    Returns [] if the document has no detectable topics or extraction failed.
    """
    try:
        raw_topics: List[Dict[str, Any]] = extract_document_topics(pdf_data)
    except Exception:
        return []

    result: List[TopicInfo] = []
    for t in raw_topics:
        try:
            result.append(TopicInfo(
                section=str(t.get("section", "")),
                heading=str(t.get("heading", t.get("section", ""))),
                char_count=int(t.get("char_count", 0)),
                page_numbers=[int(p) for p in t.get("page_numbers", []) if p is not None],
                basis=str(t.get("basis", "heading")),
            ))
        except Exception:
            continue
    return result


async def process_and_store_document(
    pdf_bytes: bytes,
    filename: str,
    db: AsyncSession,
    uploads_dir: Path,
) -> Dict[str, Any]:
    """
    Main service function called by the upload endpoint.

    1. Computes SHA-256 fingerprint.
    2. Checks whether this exact document is already stored.
    3. Calls the existing extract_text_from_pdf() (unchanged).
    4. Persists PDF bytes to disk (once per unique fingerprint).
    5. Writes / returns the Document ORM record.

    Returns a dict suitable for constructing DocumentUploadResponse.
    """
    doc_id = _sha256(pdf_bytes)

    # ── De-duplication check ─────────────────────────────────────────────────
    stmt = select(Document).where(Document.id == doc_id)
    existing: Optional[Document] = (await db.execute(stmt)).scalars().first()

    if existing:
        # Document already exists — recompute topics from stored PDF bytes
        pdf_path = uploads_dir / f"{doc_id}.pdf"
        pdf_data = extract_text_from_pdf(str(pdf_path)) if pdf_path.exists() else extract_text_from_pdf(pdf_bytes)
        topics = _safe_topics(pdf_data)
        return {
            "document_id": existing.id,
            "filename": existing.filename,
            "page_count": existing.page_count,
            "char_count": existing.char_count,
            "is_valid": existing.is_valid,
            "truncated": False,
            "preview": existing.preview or "",
            "topics": topics,
            "already_existed": True,
            "created_at": existing.created_at,
        }

    # ── Extract text using the existing, unmodified pdf_processor function ────
    pdf_data: Dict[str, Any] = extract_text_from_pdf(pdf_bytes)

    # ── Persist PDF to disk (one file per fingerprint) ───────────────────────
    pdf_path = uploads_dir / f"{doc_id}.pdf"
    if not pdf_path.exists():
        pdf_path.write_bytes(pdf_bytes)

    # ── Extract topics using the existing diagnostic module ───────────────────
    topics = _safe_topics(pdf_data) if pdf_data.get("is_valid") else []

    # ── Persist document metadata to SQLite ───────────────────────────────────
    doc = Document(
        id=doc_id,
        filename=filename,
        page_count=pdf_data.get("page_count", 0),
        char_count=pdf_data.get("final_char_count", 0),
        preview=pdf_data.get("preview", "")[:2000],  # cap stored preview size
        is_valid=bool(pdf_data.get("is_valid", False)),
        error_message=pdf_data.get("error_message"),
        pdf_path=str(pdf_path.relative_to(uploads_dir.parent)),
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    return {
        "document_id": doc_id,
        "filename": filename,
        "page_count": doc.page_count,
        "char_count": doc.char_count,
        "is_valid": doc.is_valid,
        "truncated": bool(pdf_data.get("truncated", False)),
        "preview": doc.preview or "",
        "topics": topics,
        "already_existed": False,
        "created_at": doc.created_at,
    }
