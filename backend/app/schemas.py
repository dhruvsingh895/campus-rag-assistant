"""Pydantic request/response models for the public API."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    document_id: UUID | None = Field(
        default=None,
        description="Optional document to restrict retrieval to (e.g. a file just uploaded from Ask)",
    )

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters")
        return cleaned


class SourceItem(BaseModel):
    index: int = Field(description="Citation number used in the answer as [index]")
    chunk_id: int
    document_id: UUID
    filename: str
    page: int
    passage: str = Field(description="Full retrieved chunk the answer is grounded in")
    quote: str = Field(description="Short supporting quote from the passage")
    score: float


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class AskResponse(BaseModel):
    query_id: UUID
    question: str
    answer: str
    answerable: bool
    refused: bool
    sources: list[SourceItem]
    model: str
    provider: str
    retrieval_mode: str
    latency_ms: int
    retrieval_ms: int
    generation_ms: int
    usage: Usage


class FeedbackRequest(BaseModel):
    query_id: UUID
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)

    @field_validator("comment")
    @classmethod
    def _clean_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    query_id: UUID
    helpful: bool
    comment: str | None
    created_at: datetime


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    content_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    flagged_chunks: int
    status: str
    created_at: datetime


class HealthResponse(BaseModel):
    status: str
    database: str
    documents: int
    provider: str
    llm_model: str
    embed_model: str
    retrieval_mode: str
    rerank_enabled: bool


class ErrorResponse(BaseModel):
    detail: str
