"""Retrieval tests: RRF fusion, dense/keyword evidence and reranking over real pgvector."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.config import get_settings
from app.db import SessionLocal
from app.ingestion import clear_all_documents, ingest_document
from app.reranker import Reranker
from app.retrieval import (
    RetrievedChunk,
    dense_search,
    keyword_search,
    retrieve,
    rrf_merge,
    vector_literal,
)
from tests.conftest import ATTENDANCE_TEXT

OTHER_TEXT = (
    "Northbridge University Library Guide\n\n"
    "The library is open from 08:00 to 22:00 on weekdays and from 10:00 to 18:00 on Saturdays. "
    "Students may borrow up to five books for fourteen days. "
    "The code NB-LIB-7 applies to group study room bookings."
)


def _chunk(chunk_id: int, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=uuid4(),
        filename="doc.txt",
        page=1,
        chunk_index=chunk_id,
        content=f"chunk {chunk_id}",
        score=score,
    )


def _ingest_two_docs(fake_provider, settings=None):
    settings = settings or get_settings()
    with SessionLocal() as db:
        ingest_document(
            db, fake_provider, settings, filename="policy.txt", data=ATTENDANCE_TEXT.encode()
        )
        ingest_document(
            db, fake_provider, settings, filename="library.txt", data=OTHER_TEXT.encode()
        )


# --------------------------------------------------------------------------- pure functions


def test_vector_literal_formats_floats() -> None:
    assert vector_literal([1, -0.5, 0.25]) == "[1.00000000,-0.50000000,0.25000000]"


def test_rrf_ranks_chunk_found_by_both_lists_highest() -> None:
    dense = [_chunk(10), _chunk(20), _chunk(30)]
    keyword = [_chunk(40), _chunk(20), _chunk(50)]
    merged = rrf_merge(dense, keyword, rrf_k=60, limit=10)
    # 20 is rank 2 in both lists (2/62); single-list rank-1 chunks score 1/61.
    assert [chunk.chunk_id for chunk in merged] == [20, 10, 40, 30, 50]
    top = merged[0]
    assert top.dense_rank == 2 and top.keyword_rank == 2
    assert top.dense_score == 0.0 and top.keyword_score == 0.0
    assert top.score == pytest.approx(2 / 62)
    # Ties on score put a chunk with a dense rank first, then keyword-only chunks.
    assert merged[1].dense_rank == 1 and merged[2].dense_rank is None and merged[2].keyword_rank == 1
    single = next(chunk for chunk in merged if chunk.chunk_id == 40)
    assert single.dense_rank is None and single.keyword_rank == 1
    assert single.score == pytest.approx(1 / 61)


def test_rrf_respects_limit() -> None:
    merged = rrf_merge([_chunk(i) for i in range(1, 8)], [_chunk(i) for i in range(5, 12)], rrf_k=60, limit=5)
    assert len(merged) == 5


def test_rrf_handles_empty_lists() -> None:
    assert rrf_merge([], [], rrf_k=60, limit=5) == []
    only_dense = rrf_merge([_chunk(1), _chunk(2)], [], rrf_k=60, limit=5)
    assert [chunk.chunk_id for chunk in only_dense] == [1, 2]
    only_keyword = rrf_merge([], [_chunk(3)], rrf_k=60, limit=5)
    assert [chunk.chunk_id for chunk in only_keyword] == [3]


# --------------------------------------------------------------------------- database retrieval


def test_dense_search_finds_closest_chunk(fake_provider) -> None:
    settings = get_settings()
    _ingest_two_docs(fake_provider, settings)
    with SessionLocal() as db:
        # Fake embeddings are hashed bags of words, so reuse exact wording for a clear ranking.
        query_vector = fake_provider.embed(
            ["Students must attend at least 80% of scheduled classes."], task="query"
        ).vectors[0]
        results = dense_search(db, query_vector, limit=5)
    assert results
    assert results[0].filename == "policy.txt"
    assert "80%" in results[0].content
    assert 0.0 < results[0].score <= 1.0001
    assert results[0].page == 1


def test_keyword_search_matches_rare_token(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    with SessionLocal() as db:
        results = keyword_search(db, "NB-LIB-7 group study room", limit=5)
    assert len(results) == 1
    assert results[0].filename == "library.txt"
    assert results[0].keyword_score is None  # RAW SQL alias maps to `score`
    assert results[0].score >= 0


def test_dense_and_keyword_search_can_scope_to_one_document(fake_provider) -> None:
    from app.models import Document

    _ingest_two_docs(fake_provider)
    with SessionLocal() as db:
        policy_doc = db.scalar(select(Document).where(Document.filename == "policy.txt"))
        library_doc = db.scalar(select(Document).where(Document.filename == "library.txt"))
        assert policy_doc is not None and library_doc is not None

        # Unscoped dense search prefers the attendance policy; scoping to the library excludes it.
        query_vector = fake_provider.embed(
            ["Students must attend at least 80% of scheduled classes."], task="query"
        ).vectors[0]
        assert dense_search(db, query_vector, limit=5)[0].filename == "policy.txt"
        scoped_dense = dense_search(db, query_vector, limit=5, document_id=library_doc.id)
        assert scoped_dense
        assert {chunk.filename for chunk in scoped_dense} == {"library.txt"}

        # Keyword search is filtered both ways.
        assert keyword_search(db, "NB-LIB-7", limit=5, document_id=policy_doc.id) == []
        scoped_keyword = keyword_search(db, "NB-LIB-7", limit=5, document_id=library_doc.id)
        assert [chunk.filename for chunk in scoped_keyword] == ["library.txt"]


def test_retrieve_scopes_to_uploaded_document(fake_provider) -> None:
    from app.models import Document

    _ingest_two_docs(fake_provider)
    settings = get_settings()
    with SessionLocal() as db:
        library_doc = db.scalar(select(Document).where(Document.filename == "library.txt"))
        assert library_doc is not None
        result = retrieve(
            db,
            fake_provider,
            "Students must attend at least 80% of scheduled classes.",
            settings,
            document_id=library_doc.id,
        )
    assert result.chunks
    assert {chunk.filename for chunk in result.chunks} == {"library.txt"}


def test_keyword_search_with_stopwords_only_returns_nothing(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    with SessionLocal() as db:
        assert keyword_search(db, "the and of", limit=5) == []


class _FixedReranker(Reranker):
    def __init__(self, preferred_phrase: str) -> None:
        self.preferred_phrase = preferred_phrase
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [10.0 if self.preferred_phrase in passage else 0.1 for passage in passages]


def test_retrieve_dense_returns_top_k(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    settings = get_settings()
    with SessionLocal() as db:
        result = retrieve(
            db,
            fake_provider,
            "Students must attend at least 80% of scheduled classes.",
            settings,
        )
    assert result.retrieval_mode == "dense"
    assert result.reranked is False
    assert len(result.chunks) == min(settings.top_k, 2)
    assert result.chunks[0].filename == "policy.txt"
    assert result.embed_tokens > 0


def test_retrieve_dense_respects_top_k(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    settings = get_settings().model_copy(update={"top_k": 1})
    with SessionLocal() as db:
        result = retrieve(db, fake_provider, "NB-LIB-7 group study room", settings)
    assert len(result.chunks) == 1


def test_retrieve_hybrid_fuses_keyword_evidence(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    settings = get_settings().model_copy(update={"retrieval_mode": "hybrid"})
    with SessionLocal() as db:
        result = retrieve(db, fake_provider, "NB-LIB-7", settings)
    assert result.retrieval_mode == "hybrid"
    top_ids = [chunk.filename for chunk in result.chunks]
    assert "library.txt" in top_ids
    library_chunk = next(chunk for chunk in result.chunks if chunk.filename == "library.txt")
    assert library_chunk.keyword_rank is not None
    assert library_chunk.keyword_score is not None


def test_retrieve_with_reranker_promotes_preferred_passage(fake_provider) -> None:
    _ingest_two_docs(fake_provider)
    settings = get_settings().model_copy(update={"top_k": 1, "rerank_candidates": 5})
    reranker = _FixedReranker("NB-LIB-7")
    query = "Students must attend at least 80% of scheduled classes."
    with SessionLocal() as db:
        result = retrieve(db, fake_provider, query, settings, reranker=reranker)
    assert result.reranked is True
    assert len(result.chunks) == 1
    assert result.chunks[0].filename == "library.txt"
    assert result.chunks[0].score == 10.0
    assert len(reranker.calls) == 1
    assert reranker.calls[0][0] == query


def test_retrieve_hybrid_with_reranker_and_empty_corpus(fake_provider) -> None:
    settings = get_settings().model_copy(update={"retrieval_mode": "hybrid"})
    reranker = _FixedReranker("anything")
    with SessionLocal() as db:
        result = retrieve(db, fake_provider, "Any question?", settings, reranker=reranker)
    assert result.chunks == []
    assert result.reranked is True
    assert reranker.calls == []


def test_clear_all_documents_removes_chunks_and_rows(fake_provider) -> None:
    from sqlalchemy import func, select

    from app.models import Chunk, Document

    settings = get_settings()
    _ingest_two_docs(fake_provider, settings)
    with SessionLocal() as db:
        removed = clear_all_documents(db, settings)
        assert removed == 2
        assert db.scalar(select(func.count()).select_from(Document)) == 0
        assert db.scalar(select(func.count()).select_from(Chunk)) == 0
