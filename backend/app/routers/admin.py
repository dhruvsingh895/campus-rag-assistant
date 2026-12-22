"""Admin-only endpoints: upload and delete documents."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.ai import AIProvider, get_ai_provider
from app.config import Settings, get_settings
from app.db import get_db
from app.ingestion import delete_document, ingest_document
from app.rate_limit import limiter
from app.schemas import DocumentResponse
from app.security import UploadError, verify_admin_key

router = APIRouter(
    prefix="/api/documents",
    tags=["admin"],
    dependencies=[Depends(verify_admin_key)],
)
_settings = get_settings()


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF or TXT file (admin only)",
)
@limiter.limit(_settings.rate_limit_admin)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    provider: AIProvider = Depends(get_ai_provider),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    max_bytes = settings.max_upload_bytes
    if file.size is not None and file.size > max_bytes:
        raise UploadError(413, f"File is too large. The maximum size is {settings.max_upload_mb} MB.")
    data = file.file.read(max_bytes + 1)
    document = ingest_document(
        db, provider, settings, filename=file.filename or "", data=data
    )
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
@limiter.limit(_settings.rate_limit_admin)
def remove_document(
    request: Request,
    document_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    if not delete_document(db, settings, document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
