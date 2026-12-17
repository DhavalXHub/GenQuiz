"""
schemas/document.py — Pydantic request/response schemas for the Documents API.

These are pure data-transfer objects — they do NOT replace the existing
GeneratedQuiz / GeneratedQuestion Pydantic models in quiz_generator.py.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class TopicInfo(BaseModel):
    """A single document topic returned by extract_document_topics()."""
    section: str
    heading: str
    char_count: int
    page_numbers: List[int] = []
    basis: str = "heading"


class DocumentUploadResponse(BaseModel):
    """Response returned after a successful PDF upload."""
    document_id: str = Field(..., description="SHA-256 hex fingerprint of the PDF bytes")
    filename: str
    page_count: int
    char_count: int
    is_valid: bool
    truncated: bool
    preview: str
    topics: List[TopicInfo]
    already_existed: bool = Field(
        False,
        description="True when this exact PDF was already uploaded previously (fingerprint match)",
    )
    created_at: Optional[datetime] = None


class DocumentSummary(BaseModel):
    """Lightweight listing entry for GET /api/documents."""
    document_id: str
    filename: str
    page_count: int
    char_count: int
    is_valid: bool
    created_at: Optional[datetime] = None
    version_count: int = 1
    all_ids: List[str] = []
    file_size_bytes: Optional[int] = None


class DocumentDetail(DocumentSummary):
    """Full document record including extracted text preview."""
    preview: str
    topics: List[TopicInfo]


class DocumentUploadError(BaseModel):
    filename: str
    error: str


class MultiDocumentUploadResponse(BaseModel):
    documents: List[DocumentUploadResponse]
    uploaded_count: int
    total_count: int
    failed: List[DocumentUploadError] = []


class ErrorResponse(BaseModel):
    """Standard error envelope returned by all API error responses."""
    error: str
    detail: Optional[str] = None
    code: Optional[str] = None
