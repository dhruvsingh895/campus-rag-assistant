"""Public endpoints: health, document list, ask and feedback."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai import AIProvider, get_ai_provider
from app.answering import answer_question
from app.config import Settings, get_settings
from app.db import get_db
from app.dependencies import get_optional_reranker
from app.models import Document, Feedback, QueryLog
from app.rate_limit import limiter
from app.reranker import Reranker
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    SourceItem,
    Usage,
)

router = APIRouter(prefix="/api", tags=["public"])
_settings = get_settings()


@router.get("/", include_in_schema=False)
def api_root() -> dict[str, str]:
    return {"name": "Campus RAG Assistant API", "docs": "/docs", "health": "/api/health"}


@router.get("/health", response_model=HealthResponse)
def health(
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    provider: AIProvider = Depends(get_ai_provider),
) -> HealthResponse:
    try:
        db.execute(text("SELECT 1"))
        documents = int(db.scalar(select(func.count()).select_from(Document)) or 0)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable.") from exc
    return HealthResponse(
        status="ok",
        database="ok",
        documents=documents,
        provider=provider.provider_name,
        llm_model=provider.llm_model,
        embed_model=provider.embed_model,
        retrieval_mode=settings.retrieval_mode,
        rerank_enabled=settings.rerank_enabled,
    )


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db)) -> list[Document]:
    return list(db.scalars(select(Document).order_by(Document.created_at.desc(), Document.id)).all())


@router.post("/ask", response_model=AskResponse)
@limiter.limit(_settings.rate_limit_ask)
def ask(
    request: Request,
    payload: AskRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    provider: AIProvider = Depends(get_ai_provider),
    reranker: Reranker | None = Depends(get_optional_reranker),
) -> AskResponse:
    outcome = answer_question(
        db,
        provider,
        payload.question,
        settings,
        reranker=reranker,
        document_id=payload.document_id,
    )
    sources = [
        SourceItem(
            index=source.index,
            chunk_id=source.chunk.chunk_id,
            document_id=source.chunk.document_id,
            filename=source.chunk.filename,
            page=source.chunk.page,
            passage=source.chunk.content,
            quote=source.quote,
            score=round(float(source.chunk.score), 6),
        )
        for source in outcome.sources
    ]
    return AskResponse(
        query_id=outcome.query_id,
        question=outcome.question,
        answer=outcome.answer,
        answerable=outcome.answerable,
        refused=outcome.refused,
        sources=sources,
        model=outcome.model,
        provider=outcome.provider,
        retrieval_mode=outcome.retrieval_mode,
        latency_ms=outcome.latency_ms,
        retrieval_ms=outcome.retrieval_ms,
        generation_ms=outcome.generation_ms,
        usage=Usage(prompt_tokens=outcome.prompt_tokens, completion_tokens=outcome.completion_tokens),
    )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit(_settings.rate_limit_feedback)
def submit_feedback(
    request: Request,
    response: Response,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> Feedback:
    feedback = db.scalar(select(Feedback).where(Feedback.query_id == payload.query_id))
    if feedback is None:
        if db.get(QueryLog, payload.query_id) is None:
            raise HTTPException(status_code=404, detail="Unknown query_id. Ask a question first.")
        feedback = Feedback(
            query_id=payload.query_id, helpful=payload.helpful, comment=payload.comment
        )
        db.add(feedback)
    else:
        # One feedback row per query: re-submitting updates it and returns 200 instead of 201.
        response.status_code = status.HTTP_200_OK
        feedback.helpful = payload.helpful
        feedback.comment = payload.comment
    db.commit()
    db.refresh(feedback)
    return feedback
