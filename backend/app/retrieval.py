"""Retrieval: pgvector dense search, PostgreSQL full-text search, RRF fusion and optional reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ai.base import AIProvider
from app.config import Settings
from app.reranker import Reranker

logger = logging.getLogger(__name__)

_DENSE_SQL = text(
    """
    SELECT c.id AS chunk_id,
           c.document_id,
           d.filename,
           c.page_number AS page,
           c.chunk_index,
           c.content,
           1 - (c.embedding <=> CAST(:qvec AS vector)) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.status = 'ready'
      AND (CAST(:document_id AS uuid) IS NULL OR c.document_id = CAST(:document_id AS uuid))
    ORDER BY c.embedding <=> CAST(:qvec AS vector), c.id
    LIMIT :limit
    """
)

_KEYWORD_SQL = text(
    """
    WITH q AS (SELECT websearch_to_tsquery('english', :question) AS query)
    SELECT c.id AS chunk_id,
           c.document_id,
           d.filename,
           c.page_number AS page,
           c.chunk_index,
           c.content,
           ts_rank_cd(c.content_tsv, q.query) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    CROSS JOIN q
    WHERE d.status = 'ready'
      AND c.content_tsv @@ q.query
      AND (CAST(:document_id AS uuid) IS NULL OR c.document_id = CAST(:document_id AS uuid))
    ORDER BY score DESC, c.id
    LIMIT :limit
    """
)


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: UUID
    filename: str
    page: int
    chunk_index: int
    content: str
    score: float
    dense_rank: int | None = None
    keyword_rank: int | None = None
    dense_score: float | None = None
    keyword_score: float | None = None


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    embed_tokens: int
    retrieval_mode: str
    reranked: bool


def vector_literal(vector: list[float]) -> str:
    """pgvector text representation, passed as a parameter and cast to vector in SQL."""
    return "[" + ",".join(f"{float(value):.8f}" for value in vector) + "]"


def _row_to_chunk(row: object) -> RetrievedChunk:
    mapping = row._mapping  # type: ignore[attr-defined]
    return RetrievedChunk(
        chunk_id=int(mapping["chunk_id"]),
        document_id=mapping["document_id"],
        filename=str(mapping["filename"]),
        page=int(mapping["page"]),
        chunk_index=int(mapping["chunk_index"]),
        content=str(mapping["content"]),
        score=float(mapping["score"] or 0.0),
    )


def _document_filter(document_id: UUID | None) -> str | None:
    return None if document_id is None else str(document_id)


def dense_search(
    db: Session,
    query_vector: list[float],
    limit: int,
    *,
    document_id: UUID | None = None,
) -> list[RetrievedChunk]:
    rows = db.execute(
        _DENSE_SQL,
        {
            "qvec": vector_literal(query_vector),
            "limit": int(limit),
            "document_id": _document_filter(document_id),
        },
    ).all()
    return [_row_to_chunk(row) for row in rows]


def keyword_search(
    db: Session,
    question: str,
    limit: int,
    *,
    document_id: UUID | None = None,
) -> list[RetrievedChunk]:
    rows = db.execute(
        _KEYWORD_SQL,
        {
            "question": question,
            "limit": int(limit),
            "document_id": _document_filter(document_id),
        },
    ).all()
    return [_row_to_chunk(row) for row in rows]


def rrf_merge(
    dense: list[RetrievedChunk],
    keyword: list[RetrievedChunk],
    *,
    rrf_k: int,
    limit: int,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score = sum(1 / (rrf_k + rank)) over both ranked lists."""
    merged: dict[int, RetrievedChunk] = {}
    scores: dict[int, float] = {}

    for rank, chunk in enumerate(dense, start=1):
        merged[chunk.chunk_id] = replace(chunk, dense_rank=rank, dense_score=chunk.score)
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, chunk in enumerate(keyword, start=1):
        contribution = 1.0 / (rrf_k + rank)
        if chunk.chunk_id in merged:
            existing = merged[chunk.chunk_id]
            existing.keyword_rank = rank
            existing.keyword_score = chunk.score
            scores[chunk.chunk_id] += contribution
        else:
            merged[chunk.chunk_id] = replace(
                chunk, keyword_rank=rank, keyword_score=chunk.score, dense_rank=None, dense_score=None
            )
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + contribution

    for chunk_id, chunk in merged.items():
        chunk.score = scores[chunk_id]

    ordered = sorted(
        merged.values(),
        key=lambda c: (
            -c.score,
            c.dense_rank is None,
            c.dense_rank or 10**9,
            c.keyword_rank or 10**9,
            c.chunk_id,
        ),
    )
    return ordered[:limit]


def retrieve(
    db: Session,
    provider: AIProvider,
    question: str,
    settings: Settings,
    *,
    reranker: Reranker | None = None,
    document_id: UUID | None = None,
) -> RetrievalResult:
    """Embed the question, retrieve candidates, optionally rerank, and return the top_k chunks.

    When document_id is provided, only chunks from that ready document are eligible, which keeps
    answers scoped to a file the user just uploaded.
    """
    top_k = settings.top_k
    mode = settings.retrieval_mode
    reranked = reranker is not None

    if mode == "dense":
        pool = max(settings.rerank_candidates, top_k) if reranked else top_k
    else:  # hybrid
        pool = max(settings.hybrid_candidates, top_k)
        if reranked:
            pool = max(pool, settings.rerank_candidates)

    embedding = provider.embed([question], task="query")
    if len(embedding.vectors) != 1:
        from app.ai.base import AIProviderError

        raise AIProviderError("Query embedding returned an unexpected number of vectors.")
    dense_chunks = dense_search(db, embedding.vectors[0], pool, document_id=document_id)

    if mode == "dense":
        candidates = dense_chunks
    else:
        keyword_chunks = keyword_search(db, question, pool, document_id=document_id)
        candidates = rrf_merge(dense_chunks, keyword_chunks, rrf_k=settings.rrf_k, limit=pool)

    if reranked and candidates:
        scores = reranker.rerank(question, [chunk.content for chunk in candidates])
        for chunk, score in zip(candidates, scores, strict=True):
            chunk.score = float(score)
        candidates = sorted(candidates, key=lambda c: (-c.score, c.chunk_id))

    final = candidates[:top_k]
    logger.info(
        "retrieval_completed",
        extra={
            "event": "retrieval_completed",
            "retrieval_mode": mode,
            "reranked": reranked,
            "candidates": len(candidates),
            "returned": len(final),
            "top_score": round(final[0].score, 4) if final else None,
            "embed_tokens": embedding.prompt_tokens,
        },
    )
    return RetrievalResult(
        chunks=final,
        embed_tokens=embedding.prompt_tokens,
        retrieval_mode=mode,
        reranked=reranked,
    )
