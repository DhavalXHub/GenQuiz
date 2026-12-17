"""
api/documents.py — /api/documents router.

Endpoints:
  POST /api/documents/upload  — Upload a PDF, extract text, store metadata.
  GET  /api/documents         — List previously uploaded documents.
  GET  /api/documents/{doc_id} — Get document details and topics.
  GET  /api/documents/{doc_id}/topics — Get document topics only.
"""

from __future__ import annotations

from typing import List
from pathlib import Path
from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import settings
from ..database import get_db
from ..models import Document
from ..schemas.document import (
    DocumentDetail,
    DocumentSummary,
    DocumentUploadResponse,
    MultiDocumentUploadResponse,
    DocumentUploadError,
    TopicInfo,
)
from ..schemas.quiz import QuizSummaryResponse
from ..services.document_service import _safe_topics, process_and_store_document
from ..services.quiz_service import get_quizzes_by_document

router = APIRouter(prefix="/api/documents", tags=["Documents"])


# ---------------------------------------------------------------------------
# POST /api/documents/upload
# ---------------------------------------------------------------------------

@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF document",
    description=(
        "Accepts a PDF file, validates it, extracts text using PyMuPDF, computes a SHA-256 "
        "fingerprint, persists metadata to SQLite, and returns page count, text preview, "
        "and available document topics derived from section headings."
    ),
    responses={
        400: {"description": "Invalid file type or corrupted PDF"},
        413: {"description": "File exceeds the 25 MB limit"},
        422: {"description": "Validation error"},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="A text-based PDF file (max 25 MB)"),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:

    # ── MIME type validation ──────────────────────────────────────────────────
    if file.content_type not in settings.allowed_content_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only PDF files are accepted. Received: '{file.content_type}'",
        )

    # ── Read file bytes ───────────────────────────────────────────────────────
    pdf_bytes = await file.read()

    # ── Size limit check ──────────────────────────────────────────────────────
    if len(pdf_bytes) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size {len(pdf_bytes) // 1024} KB exceeds the {limit_mb} MB limit.",
        )

    # ── PDF magic-bytes validation (must start with %PDF) ─────────────────────
    if not pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file does not appear to be a valid PDF (missing %PDF header).",
        )

    # ── Delegate to service layer ─────────────────────────────────────────────
    safe_filename = Path(file.filename or "uploaded.pdf").name
    result = await process_and_store_document(
        pdf_bytes=pdf_bytes,
        filename=safe_filename,
        db=db,
        uploads_dir=settings.uploads_dir,
    )

    return DocumentUploadResponse(**result)



# ---------------------------------------------------------------------------
# POST /api/documents/upload-multiple
# ---------------------------------------------------------------------------

@router.post(
    "/upload-multiple",
    response_model=MultiDocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload multiple PDF documents (at least 5 PDFs simultaneously)",
    description=(
        "Accepts multiple PDF files, validates each file (MIME, magic bytes, size, readability), "
        "extracts text with PyMuPDF, persists to SQLite, and returns metadata and topics for all valid files."
    ),
    responses={
        400: {"description": "Invalid files or corrupted PDFs"},
        413: {"description": "File exceeds 25 MB limit"},
    },
)
async def upload_multiple_documents(
    files: List[UploadFile] = File(..., description="List of PDF files (max 25 MB each, up to 10 files)"),
    db: AsyncSession = Depends(get_db),
) -> MultiDocumentUploadResponse:
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files provided for upload.")
    if len(files) > 10:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Maximum 10 files can be uploaded simultaneously.")

    responses: List[DocumentUploadResponse] = []
    failed: List[DocumentUploadError] = []

    for file in files:
        safe_filename = Path(file.filename or "uploaded.pdf").name
        # Extension & MIME check
        if file.content_type not in settings.allowed_content_types and not safe_filename.lower().endswith(".pdf"):
            failed.append(DocumentUploadError(filename=safe_filename, error="Only PDF files are accepted."))
            continue

        pdf_bytes = await file.read()
        if len(pdf_bytes) > settings.max_upload_bytes:
            limit_mb = settings.max_upload_bytes // (1024 * 1024)
            failed.append(DocumentUploadError(filename=safe_filename, error=f"File size exceeds {limit_mb} MB limit."))
            continue

        if not pdf_bytes.startswith(b"%PDF"):
            failed.append(DocumentUploadError(filename=safe_filename, error="Invalid PDF header (missing %PDF)."))
            continue

        try:
            result = await process_and_store_document(
                pdf_bytes=pdf_bytes,
                filename=safe_filename,
                db=db,
                uploads_dir=settings.uploads_dir,
            )
            if not result.get("is_valid", False):
                failed.append(DocumentUploadError(filename=safe_filename, error="Corrupted or unreadable PDF document."))
                continue
            responses.append(DocumentUploadResponse(**result))
        except Exception as exc:
            failed.append(DocumentUploadError(filename=safe_filename, error=f"Processing failed: {str(exc)}"))

    if not responses and failed:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="; ".join(f"{f.filename}: {f.error}" for f in failed))

    return MultiDocumentUploadResponse(
        documents=responses,
        uploaded_count=len(responses),
        total_count=len(files),
        failed=failed,
    )

# ---------------------------------------------------------------------------
# GET /api/documents
# ---------------------------------------------------------------------------

@router.get(
    "",
    response_model=List[DocumentSummary],
    summary="List uploaded documents",
)
async def list_documents(
    deduplicate: bool = True,
    db: AsyncSession = Depends(get_db),
) -> List[DocumentSummary]:
    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    docs = result.scalars().all()

    if not deduplicate:
        summaries = []
        for d in docs:
            pdf_path = settings.uploads_dir / f"{d.id}.pdf"
            size_b = pdf_path.stat().st_size if pdf_path.exists() else None
            summaries.append(
                DocumentSummary(
                    document_id=d.id,
                    filename=d.filename,
                    page_count=d.page_count,
                    char_count=d.char_count,
                    is_valid=d.is_valid,
                    created_at=d.created_at,
                    version_count=1,
                    all_ids=[d.id],
                    file_size_bytes=size_b,
                )
            )
        return summaries

    # Deduplicate documents grouped by (normalized filename, char_count)
    grouped: dict[tuple[str, int], list[Document]] = {}
    for d in docs:
        key = (d.filename.strip().lower(), d.char_count or 0)
        grouped.setdefault(key, []).append(d)

    deduped_summaries: List[DocumentSummary] = []
    for (norm_name, char_c), group_docs in grouped.items():
        rep = group_docs[0]
        pdf_path = settings.uploads_dir / f"{rep.id}.pdf"
        size_b = pdf_path.stat().st_size if pdf_path.exists() else None
        deduped_summaries.append(
            DocumentSummary(
                document_id=rep.id,
                filename=rep.filename,
                page_count=rep.page_count,
                char_count=rep.char_count,
                is_valid=rep.is_valid,
                created_at=rep.created_at,
                version_count=len(group_docs),
                all_ids=[item.id for item in group_docs],
                file_size_bytes=size_b,
            )
        )

    deduped_summaries.sort(key=lambda x: x.created_at or datetime.min, reverse=True)
    return deduped_summaries


# ---------------------------------------------------------------------------
# GET /api/documents/{doc_id}
# ---------------------------------------------------------------------------

@router.get(
    "/{doc_id}",
    response_model=DocumentDetail,
    summary="Get document details",
)
async def get_document(doc_id: str, db: AsyncSession = Depends(get_db)) -> DocumentDetail:
    doc = await _get_or_404(doc_id, db)
    topics = _topics_from_disk(doc)
    return DocumentDetail(
        document_id=doc.id,
        filename=doc.filename,
        page_count=doc.page_count,
        char_count=doc.char_count,
        is_valid=doc.is_valid,
        created_at=doc.created_at,
        preview=doc.preview or "",
        topics=topics,
    )


# ---------------------------------------------------------------------------
# GET /api/documents/{doc_id}/topics
# ---------------------------------------------------------------------------

@router.get(
    "/{doc_id}/topics",
    response_model=List[TopicInfo],
    summary="Get document topics",
    description="Returns the section headings extracted from the document, used for Diagnostic and Adaptive modes.",
)
async def get_document_topics(doc_id: str, db: AsyncSession = Depends(get_db)) -> List[TopicInfo]:
    doc = await _get_or_404(doc_id, db)
    return _topics_from_disk(doc)


# ---------------------------------------------------------------------------
# GET /api/documents/{doc_id}/quizzes
# ---------------------------------------------------------------------------

@router.get(
    "/{doc_id}/quizzes",
    response_model=List[QuizSummaryResponse],
    summary="List all quizzes generated for a document",
)
async def get_document_quizzes(doc_id: str, db: AsyncSession = Depends(get_db)) -> List[QuizSummaryResponse]:
    await _get_or_404(doc_id, db)
    return await get_quizzes_by_document(doc_id, db)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _get_or_404(doc_id: str, db: AsyncSession) -> Document:
    stmt = select(Document).where(Document.id == doc_id)
    doc = (await db.execute(stmt)).scalars().first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    return doc


def _topics_from_disk(doc: Document) -> List[TopicInfo]:
    """Re-extracts topics from the stored PDF file. Fast — no model involved."""
    if not doc.is_valid or not doc.pdf_path:
        return []
    pdf_full_path = settings.uploads_dir.parent / doc.pdf_path
    if not pdf_full_path.exists():
        return []
    try:
        import sys
        from pathlib import Path
        project_root = Path(__file__).resolve().parents[4]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from pdf_processor import extract_text_from_pdf
        pdf_data = extract_text_from_pdf(str(pdf_full_path))
        return _safe_topics(pdf_data)
    except Exception:
        return []
