"""Retrieval: pgvector dense search, PostgreSQL full-text search, RRF fusion and optional reranking.

When answering, ``retrieve(..., expand_context=True)`` adds a token-bounded context window around
the top-k hits: neighbouring chunks, full small document-scoped files, and document-order passages
for overview, list and ordinal questions (for example "what is the document about?" or "tell me the
second question"). This keeps citations grounded while giving the model enough surrounding text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Literal
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ai.base import AIProvider
from app.chunking import count_tokens
from app.config import Settings
from app.reranker import Reranker

logger = logging.getLogger(__name__)

QueryIntent = Literal["overview", "list", "ordinal", "general"]

_PROMPT_OVERHEAD_TOKENS = 1300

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

_DOCUMENT_CHUNKS_SQL = text(
    """
    SELECT c.id AS chunk_id,
           c.document_id,
           d.filename,
           c.page_number AS page,
           c.chunk_index,
           c.content,
           0.0 AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.status = 'ready' AND c.document_id = CAST(:document_id AS uuid)
    ORDER BY c.chunk_index, c.id
    """
)

_DOCUMENT_META_SQL = text(
    """
    SELECT c.chunk_index, c.token_count
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.status = 'ready' AND c.document_id = CAST(:document_id AS uuid)
    ORDER BY c.chunk_index, c.id
    """
)

_OVERVIEW_PATTERNS = (
    re.compile(r"\b(summary|summari[sz]e|overview|synopsis|abstract|tl;?dr)\b", re.IGNORECASE),
    re.compile(
        r"\bwhat(?:'s| is| are| was| were)?\b.*\b(document|file|doc|pdf|paper|text|attachment|notes?)\b"
        r".*\b(about|cover|contain|describe|discuss|talk about|explain)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat does\b.*\b(document|file|doc|pdf|paper|text|attachment|notes?)\b"
        r".*\b(cover|contain|describe|discuss|talk about|explain)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(main|key|central)\s+(topic|idea|point|theme|subject)\b", re.IGNORECASE),
)
_OVERVIEW_EXACT = re.compile(
    r"^(?:what is (?:this|it|the (?:document|file|doc|pdf|paper|text))(?:\s+about)?|what's it about)$",
    re.IGNORECASE,
)
_ORDINAL_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|final|next|previous"
    r"|\d+(?:st|nd|rd|th))\b",
    re.IGNORECASE,
)
_ORDINAL_NOUN_RE = re.compile(
    r"\b(question|item|entry|line|point|number|no\.?|section|topic|heading|paragraph|bullet|row"
    r"|problem|example|step|chapter|page)\b",
    re.IGNORECASE,
)
_LIST_PATTERNS = (
    re.compile(r"\b(all|every|each|list|enumerate)\b", re.IGNORECASE),
    re.compile(
        r"\b(what|which|tell|show|give)\b.*\b(questions|topics|sections|items|headings|problems"
        r"|experiments|examples|steps|chapters|rules)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow many\b.*\b(questions|items|topics|sections|entries|problems|pages|chunks"
        r"|experiments|examples|steps|chapters|rules)\b",
        re.IGNORECASE,
    ),
)
_LAST_ORDINAL_RE = re.compile(r"\b(last|final)\b", re.IGNORECASE)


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


def classify_query_intent(question: str) -> QueryIntent:
    """Classify structural/overview questions that benefit from document-order context."""
    normalized = re.sub(r"\s+", " ", question).strip()
    if _ORDINAL_RE.search(normalized) and _ORDINAL_NOUN_RE.search(normalized):
        return "ordinal"
    if any(pattern.search(normalized) for pattern in _OVERVIEW_PATTERNS) or _OVERVIEW_EXACT.match(
        normalized.rstrip("?!. ")
    ):
        return "overview"
    if any(pattern.search(normalized) for pattern in _LIST_PATTERNS):
        return "list"
    return "general"


def _context_budget(settings: Settings) -> int:
    capacity = settings.llm_num_ctx - settings.llm_max_tokens - _PROMPT_OVERHEAD_TOKENS
    return max(1, min(settings.max_context_tokens, capacity))


def _document_chunk_meta(db: Session, document_id: UUID) -> list[tuple[int, int]]:
    rows = db.execute(_DOCUMENT_META_SQL, {"document_id": str(document_id)}).all()
    return [(int(row.chunk_index), int(row.token_count or 0)) for row in rows]


def _fetch_document_chunks(db: Session, document_id: UUID) -> list[RetrievedChunk]:
    rows = db.execute(_DOCUMENT_CHUNKS_SQL, {"document_id": str(document_id)}).all()
    return [_row_to_chunk(row) for row in rows]


def _fetch_document_chunks_by_indexes(
    db: Session, document_id: UUID, indexes: list[int]
) -> dict[int, RetrievedChunk]:
    if not indexes:
        return {}
    # Indexes are integers read from our own metadata table, never user input.
    index_list = ", ".join(str(int(index)) for index in sorted(set(indexes)))
    sql = text(
        f"""
        SELECT c.id AS chunk_id,
               c.document_id,
               d.filename,
               c.page_number AS page,
               c.chunk_index,
               c.content,
               0.0 AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'ready'
          AND c.document_id = CAST(:document_id AS uuid)
          AND c.chunk_index IN ({index_list})
        """
    )
    rows = db.execute(sql, {"document_id": str(document_id)}).all()
    return {int(chunk.chunk_index): chunk for chunk in (_row_to_chunk(row) for row in rows)}


def _fetch_chunks_by_keys(
    db: Session, keys: list[tuple[UUID, int]]
) -> dict[tuple[UUID, int], RetrievedChunk]:
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return {}
    clauses: list[str] = []
    params: dict[str, object] = {}
    for position, (document_id, chunk_index) in enumerate(unique_keys):
        doc_param = f"d{position}"
        index_param = f"i{position}"
        params[doc_param] = str(document_id)
        params[index_param] = int(chunk_index)
        clauses.append(
            f"(c.document_id = CAST(:{doc_param} AS uuid) AND c.chunk_index = :{index_param})"
        )
    sql = text(
        f"""
        SELECT c.id AS chunk_id,
               c.document_id,
               d.filename,
               c.page_number AS page,
               c.chunk_index,
               c.content,
               0.0 AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'ready' AND ({' OR '.join(clauses)})
        """
    )
    rows = db.execute(sql, params).all()
    return {
        (chunk.document_id, chunk.chunk_index): chunk
        for chunk in (_row_to_chunk(row) for row in rows)
    }


def _spread_order(indexes: list[int], slots: int = 12) -> list[int]:
    """Return at most ``slots`` indexes evenly spread from the first through the last."""
    if len(indexes) <= slots:
        return list(indexes)
    if slots <= 1:
        return [indexes[0]]
    positions = sorted(
        {round(step * (len(indexes) - 1) / (slots - 1)) for step in range(slots)}
    )
    return [indexes[position] for position in positions]


def _attach_scores(
    chunk: RetrievedChunk, score_map: dict[int, RetrievedChunk]
) -> RetrievedChunk:
    original = score_map.get(chunk.chunk_id)
    if original is None:
        return chunk
    return replace(
        chunk,
        score=original.score,
        dense_rank=original.dense_rank,
        keyword_rank=original.keyword_rank,
        dense_score=original.dense_score,
        keyword_score=original.keyword_score,
    )


def _select_document_context(
    db: Session,
    document_id: UUID,
    question: str,
    candidates: list[RetrievedChunk],
    top_k: int,
    budget: int,
) -> list[RetrievedChunk]:
    meta = _document_chunk_meta(db, document_id)
    if not meta:
        return candidates[:top_k]
    score_map = {chunk.chunk_id: chunk for chunk in candidates}
    meta_tokens = dict(meta)
    meta_order = [index for index, _ in meta]
    total_tokens = sum(meta_tokens.values())

    def with_scores(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return [_attach_scores(chunk, score_map) for chunk in chunks]

    # Small document-scoped files fit completely in the context budget, in document order.
    if total_tokens <= budget:
        chunks = _fetch_document_chunks(db, document_id)
        return with_scores(chunks) if chunks else candidates[:top_k]

    intent = classify_query_intent(question)
    primary = candidates[:top_k]

    if intent in {"overview", "list", "ordinal"}:
        chosen: list[int] = []
        used = 0
        chosen_set: set[int] = set()

        def add_index(index: int) -> bool:
            nonlocal used
            if index in chosen_set or index not in meta_tokens:
                return False
            tokens = meta_tokens[index]
            if chosen and used + tokens > budget:
                return False
            chosen.append(index)
            chosen_set.add(index)
            used += tokens
            return True

        if intent == "ordinal" and _LAST_ORDINAL_RE.search(question):
            ordered = list(reversed(meta_order))
        elif intent in {"overview", "list"}:
            leading = meta_order[:2]
            spread = _spread_order(meta_order)
            base_indexes = [chunk.chunk_index for chunk in primary]
            # Add the title/first passage and the tail first so even a tight context budget
            # covers both ends of the file, then fill in the middle.
            tail = [spread[-1]] if spread else []
            ordered = [meta_order[0], *tail, *leading[1:], *spread, *base_indexes, *meta_order]
        else:
            ordered = [*meta_order]

        for index in ordered:
            add_index(index)
            if used >= budget:
                break
        # Preserve document order for structural/overview questions.
        chosen.sort()
        fetched = _fetch_document_chunks_by_indexes(db, document_id, chosen)
        selected = [fetched[index] for index in chosen if index in fetched]
        return with_scores(selected) if selected else primary

    # General question on a larger doc-scoped file: ranked hits, then neighbours, then the rest of
    # the ranked candidate pool (still confined to the same document).
    selected_chunks: list[RetrievedChunk] = []
    seen_ids: set[int] = set()
    used = 0

    def add_chunk(chunk: RetrievedChunk) -> bool:
        nonlocal used
        if chunk.chunk_id in seen_ids:
            return False
        tokens = count_tokens(chunk.content)
        if selected_chunks and used + tokens > budget:
            return False
        selected_chunks.append(chunk)
        seen_ids.add(chunk.chunk_id)
        used += tokens
        return True

    for chunk in primary:
        add_chunk(chunk)
    neighbor_keys = [
        (chunk.document_id, chunk.chunk_index + delta)
        for chunk in primary
        for delta in (-1, 1)
        if chunk.chunk_index + delta >= 0
    ]
    neighbors = _fetch_chunks_by_keys(db, neighbor_keys)
    for key in neighbor_keys:
        neighbor = neighbors.get(key)
        if neighbor is not None:
            add_chunk(neighbor)
    for chunk in candidates[top_k:]:
        add_chunk(chunk)
    return selected_chunks or primary


def _select_global_context(
    db: Session,
    candidates: list[RetrievedChunk],
    top_k: int,
    budget: int,
) -> list[RetrievedChunk]:
    primary = candidates[:top_k]
    selected: list[RetrievedChunk] = []
    seen_ids: set[int] = set()
    used = 0

    def add_chunk(chunk: RetrievedChunk) -> bool:
        nonlocal used
        if chunk.chunk_id in seen_ids:
            return False
        tokens = count_tokens(chunk.content)
        if selected and used + tokens > budget:
            return False
        selected.append(chunk)
        seen_ids.add(chunk.chunk_id)
        used += tokens
        return True

    for chunk in primary:
        add_chunk(chunk)
    neighbor_keys = [
        (chunk.document_id, chunk.chunk_index + delta)
        for chunk in primary
        for delta in (-1, 1)
        if chunk.chunk_index + delta >= 0
    ]
    neighbors = _fetch_chunks_by_keys(db, neighbor_keys)
    for key in neighbor_keys:
        neighbor = neighbors.get(key)
        if neighbor is not None:
            add_chunk(neighbor)
    return selected or primary


def retrieve(
    db: Session,
    provider: AIProvider,
    question: str,
    settings: Settings,
    *,
    reranker: Reranker | None = None,
    document_id: UUID | None = None,
    expand_context: bool = False,
) -> RetrievalResult:
    """Embed the question, retrieve candidates, optionally rerank, and return context chunks.

    When document_id is provided, only chunks from that ready document are eligible, which keeps
    answers scoped to a file the user just uploaded. With ``expand_context=True`` (used by the
    answering pipeline) the returned chunks are augmented under the configured token budget:
    neighbouring chunks, complete small document-scoped files, or document-order spreads for
    overview/list/ordinal questions.
    """
    top_k = settings.top_k
    mode = settings.retrieval_mode
    reranked = reranker is not None

    if mode == "dense":
        pool = max(settings.rerank_candidates, top_k) if reranked else top_k
        if expand_context:
            pool = max(pool, top_k * 3, settings.rerank_candidates)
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

    if expand_context and candidates:
        budget = _context_budget(settings)
        if document_id is not None:
            final = _select_document_context(
                db, document_id, question, candidates, top_k, budget
            )
        else:
            final = _select_global_context(db, candidates, top_k, budget)
    else:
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
