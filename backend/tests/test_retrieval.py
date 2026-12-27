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
    _spread_order,
    classify_query_intent,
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


# --------------------------------------------------------------------------- query-aware context


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("tell me the second question of the document", "ordinal"),
        ("what is the last page about?", "ordinal"),
        ("what is the document about?", "overview"),
        ("summarize this file", "overview"),
        ("tell me all the questions", "list"),
        ("what experiments are in this lab?", "list"),
        ("how many sections are there?", "list"),
        ("What is the minimum attendance requirement?", "general"),
    ],
)
def test_classify_query_intent(question: str, expected: str) -> None:
    assert classify_query_intent(question) == expected


def test_spread_order_stays_bounded_and_includes_both_ends() -> None:
    indexes = list(range(100))
    spread = _spread_order(indexes, slots=12)
    assert len(spread) <= 12
    assert spread[0] == 0 and spread[-1] == 99
    assert spread == sorted(set(spread))
    assert _spread_order([0, 1, 2], slots=12) == [0, 1, 2]


def _ingest_long_doc(fake_provider):
    from sqlalchemy import select

    from app.models import Chunk

    base = get_settings()
    ingest_settings = base.model_copy(update={"chunk_size_tokens": 80, "chunk_overlap_tokens": 10})
    text = "\n".join(
        f"Rule {i} explains the unique policy marker KEY{i} for students in course {i}."
        for i in range(1, 121)
    )
    with SessionLocal() as db:
        document = ingest_document(
            db, fake_provider, ingest_settings, filename="long.txt", data=text.encode()
        )
        chunks = list(
            db.scalars(
                select(Chunk).where(Chunk.document_id == document.id).order_by(Chunk.chunk_index)
            ).all()
        )
        return (
            document.id,
            [(chunk.chunk_index, chunk.content, chunk.token_count) for chunk in chunks],
        )


def test_retrieve_expand_context_includes_small_document_in_order(fake_provider) -> None:
    document_id, stored = _ingest_long_doc(fake_provider)
    assert len(stored) > 3
    settings = get_settings().model_copy(update={"top_k": 1})
    with SessionLocal() as db:
        result = retrieve(
            db,
            fake_provider,
            "KEY60 policy marker",
            settings,
            document_id=document_id,
            expand_context=True,
        )
    assert [chunk.chunk_index for chunk in result.chunks] == [index for index, _, _ in stored]
    assert {chunk.filename for chunk in result.chunks} == {"long.txt"}


def test_retrieve_expand_context_ordinal_selects_from_start_or_end(fake_provider) -> None:
    document_id, stored = _ingest_long_doc(fake_provider)
    tokens = {index: token_count for index, _, token_count in stored}
    last_index = stored[-1][0]
    budget = tokens[0] + tokens[1] + 5
    settings = get_settings().model_copy(
        update={"top_k": 1, "max_context_tokens": budget, "llm_max_tokens": 2048}
    )
    with SessionLocal() as db:
        first = retrieve(
            db,
            fake_provider,
            "what is the second question?",
            settings,
            document_id=document_id,
            expand_context=True,
        )
        last_budget = tokens[last_index] + tokens[last_index - 1] + 5
        last_settings = settings.model_copy(update={"max_context_tokens": last_budget})
        last = retrieve(
            db,
            fake_provider,
            "what is the last item?",
            last_settings,
            document_id=document_id,
            expand_context=True,
        )
    assert [chunk.chunk_index for chunk in first.chunks] == [0, 1]
    assert [chunk.chunk_index for chunk in last.chunks] == [last_index - 1, last_index]


def test_retrieve_expand_context_overview_and_list_cover_head_and_tail(fake_provider) -> None:
    document_id, stored = _ingest_long_doc(fake_provider)
    first_index, last_index = stored[0][0], stored[-1][0]
    tokens = {index: token_count for index, _, token_count in stored}
    budget = tokens[first_index] + tokens[last_index] + 5
    settings = get_settings().model_copy(
        update={"top_k": 1, "max_context_tokens": budget, "llm_max_tokens": 2048}
    )
    with SessionLocal() as db:
        overview = retrieve(
            db,
            fake_provider,
            "what is this document about?",
            settings,
            document_id=document_id,
            expand_context=True,
        )
        listing = retrieve(
            db,
            fake_provider,
            "tell me all the questions",
            settings,
            document_id=document_id,
            expand_context=True,
        )
    for result in (overview, listing):
        indexes = [chunk.chunk_index for chunk in result.chunks]
        assert indexes == sorted(indexes)
        assert first_index in indexes and last_index in indexes
        assert len(indexes) < len(stored)


def test_retrieve_expand_context_adds_neighbours_for_document_question(fake_provider) -> None:
    document_id, stored = _ingest_long_doc(fake_provider)
    middle_index, middle_content, _ = stored[len(stored) // 2]
    tokens = {index: token_count for index, _, token_count in stored}
    budget = tokens[middle_index - 1] + tokens[middle_index] + tokens[middle_index + 1] + 5
    settings = get_settings().model_copy(
        update={"top_k": 1, "max_context_tokens": budget, "llm_max_tokens": 2048}
    )
    with SessionLocal() as db:
        result = retrieve(
            db,
            fake_provider,
            middle_content,
            settings,
            document_id=document_id,
            expand_context=True,
        )
    assert result.chunks[0].chunk_index == middle_index
    assert {chunk.chunk_index for chunk in result.chunks} == {
        middle_index - 1,
        middle_index,
        middle_index + 1,
    }


def test_retrieve_expand_context_adds_neighbours_for_global_question(fake_provider) -> None:
    document_id, stored = _ingest_long_doc(fake_provider)
    middle_index, middle_content, _ = stored[len(stored) // 2]
    tokens = {index: token_count for index, _, token_count in stored}
    budget = tokens[middle_index - 1] + tokens[middle_index] + tokens[middle_index + 1] + 5
    settings = get_settings().model_copy(
        update={"top_k": 1, "max_context_tokens": budget, "llm_max_tokens": 2048}
    )
    with SessionLocal() as db:
        result = retrieve(
            db, fake_provider, middle_content, settings, expand_context=True
        )
    assert result.chunks[0].chunk_index == middle_index
    assert {chunk.chunk_index for chunk in result.chunks} == {
        middle_index - 1,
        middle_index,
        middle_index + 1,
    }
    assert {str(chunk.document_id) for chunk in result.chunks} == {str(document_id)}
