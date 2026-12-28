"""Document ingestion: validate -> extract -> chunk -> embed -> persist."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ai.base import AIProvider, AIProviderError
from app.chunking import chunk_pages
from app.config import Settings
from app.extraction import ExtractionError, extract_document
from app.models import Chunk, Document
from app.security import UploadError, validate_upload

logger = logging.getLogger(__name__)


def validate_and_extract(
    filename: str, data: bytes, settings: Settings
) -> tuple[str, str, str, list, int]:
    """Run all CPU-only checks. Raises UploadError / ExtractionError with client-safe messages.

    Returns (filename, content_type, extension, chunk drafts, actual document page count).
    """
    validated = validate_upload(filename, data, settings.max_upload_bytes)
    extracted = extract_document(validated.data, validated.extension, settings.max_pdf_pages)
    drafts = chunk_pages(
        extracted.pages, settings.chunk_size_tokens, settings.chunk_overlap_tokens
    )
    if not drafts:
        raise ExtractionError(422, "No usable text could be extracted from the document.")
    return (
        validated.filename,
        validated.content_type,
        validated.extension,
        drafts,
        extracted.page_count,
    )


def ingest_document(
    db: Session,
    provider: AIProvider,
    settings: Settings,
    *,
    filename: str,
    data: bytes,
) -> Document:
    """Synchronously ingest one uploaded document (PDF, DOCX, or UTF-8 text format)."""
    started = time.perf_counter()
    safe_name, content_type, extension, drafts, page_count = validate_and_extract(
        filename, data, settings
    )

    digest = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Document).where(Document.sha256 == digest))
    if existing is not None:
        raise UploadError(409, f"This file has already been uploaded as '{existing.filename}'.")

    embedding = provider.embed([draft.content for draft in drafts], task="document")
    if len(embedding.vectors) != len(drafts):
        raise AIProviderError("Embedding count did not match chunk count.")

    document_id = uuid4()
    stored_name = f"{document_id}{extension}"
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_file = upload_dir / stored_name

    document = Document(
        id=document_id,
        filename=safe_name,
        content_type=content_type,
        size_bytes=len(data),
        sha256=digest,
        storage_path=stored_name,
        status="ready",
        page_count=page_count,
        chunk_count=len(drafts),
        flagged_chunks=sum(1 for draft in drafts if draft.flagged),
    )
    chunks = [
        Chunk(
            document_id=document_id,
            page_number=draft.page_number,
            chunk_index=draft.chunk_index,
            content=draft.content,
            token_count=draft.token_count,
            flagged=draft.flagged,
            embedding=embedding.vectors[index],
        )
        for index, draft in enumerate(drafts)
    ]

    try:
        stored_file.write_bytes(data)
        db.add(document)
        db.add_all(chunks)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        stored_file.unlink(missing_ok=True)
        raise UploadError(409, "This file has already been uploaded.") from exc
    except Exception:
        db.rollback()
        stored_file.unlink(missing_ok=True)
        raise

    duration_ms = round((time.perf_counter() - started) * 1000)
    flagged_indexes = [draft.chunk_index for draft in drafts if draft.flagged]
    if flagged_indexes:
        logger.warning(
            "prompt_injection_patterns_flagged",
            extra={
                "event": "prompt_injection_patterns_flagged",
                "document_id": str(document_id),
                "flagged_chunks": len(flagged_indexes),
                "note": "Content is kept as untrusted data and wrapped safely in prompts.",
            },
        )
    logger.info(
        "document_ingested",
        extra={
            "event": "document_ingested",
            "document_id": str(document_id),
            "document_filename": safe_name,
            "content_type": content_type,
            "size_bytes": len(data),
            "pages": document.page_count,
            "chunks": len(drafts),
            "flagged_chunks": document.flagged_chunks,
            "embedding_tokens": embedding.prompt_tokens,
            "duration_ms": duration_ms,
        },
    )
    return document


def reindex_document(
    db: Session,
    provider: AIProvider,
    settings: Settings,
    document_id: UUID,
) -> Document:
    """Re-extract, re-chunk and re-embed one stored document in place.

    Used after upgrading chunking/embedding code or settings so previously uploaded files pick up
    the current chunker without changing their document id, filename or upload timestamp.
    """
    document = db.get(Document, document_id)
    if document is None:
        raise LookupError(f"Document {document_id} was not found.")
    stored_name = Path(document.storage_path).name
    stored_file = Path(settings.upload_dir) / stored_name
    if not stored_file.is_file():
        raise FileNotFoundError(f"Stored file for document {document_id} is missing: {stored_file}")
    stored_extension = Path(stored_name).suffix.lower() or Path(document.filename).suffix.lower()
    data = stored_file.read_bytes()
    extracted = extract_document(data, stored_extension, settings.max_pdf_pages)
    drafts = chunk_pages(
        extracted.pages, settings.chunk_size_tokens, settings.chunk_overlap_tokens
    )
    if not drafts:
        raise ExtractionError(422, "No usable text could be extracted from the document.")

    embedding = provider.embed([draft.content for draft in drafts], task="document")
    if len(embedding.vectors) != len(drafts):
        raise AIProviderError("Embedding count did not match chunk count.")

    try:
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.flush()
        db.add_all(
            [
                Chunk(
                    document_id=document_id,
                    page_number=draft.page_number,
                    chunk_index=draft.chunk_index,
                    content=draft.content,
                    token_count=draft.token_count,
                    flagged=draft.flagged,
                    embedding=embedding.vectors[index],
                )
                for index, draft in enumerate(drafts)
            ]
        )
        document.page_count = extracted.page_count
        document.chunk_count = len(drafts)
        document.flagged_chunks = sum(1 for draft in drafts if draft.flagged)
        document.status = "ready"
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(document)
    logger.info(
        "document_reindexed",
        extra={
            "event": "document_reindexed",
            "document_id": str(document_id),
            "document_filename": document.filename,
            "chunks": document.chunk_count,
            "pages": document.page_count,
            "flagged_chunks": document.flagged_chunks,
            "embedding_tokens": embedding.prompt_tokens,
        },
    )
    return document


def delete_document(db: Session, settings: Settings, document_id: UUID) -> bool:
    """Delete a document row (chunks cascade) and its stored file. Returns False if not found."""
    document = db.get(Document, document_id)
    if document is None:
        return False
    stored_name = Path(document.storage_path).name
    db.delete(document)
    db.commit()
    stored_file = Path(settings.upload_dir) / stored_name
    try:
        stored_file.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning(
            "stored_file_delete_failed",
            extra={"event": "stored_file_delete_failed", "document_id": str(document_id), "error": str(exc)},
        )
    logger.info("document_deleted", extra={"event": "document_deleted", "document_id": str(document_id)})
    return True


def clear_all_documents(db: Session, settings: Settings) -> int:
    """Remove every document and stored file (used by evaluation and seeding scripts)."""
    documents = list(db.scalars(select(Document)).all())
    upload_dir = Path(settings.upload_dir)
    for document in documents:
        db.delete(document)
    db.commit()
    for document in documents:
        try:
            (upload_dir / Path(document.storage_path).name).unlink(missing_ok=True)
        except OSError:
            pass
    return len(documents)
