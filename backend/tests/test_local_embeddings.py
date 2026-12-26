"""Tests for the opt-in local FastEmbed embedding wrapper (no model download)."""

from __future__ import annotations

import pytest

from app.ai import AIProviderError, FastEmbedEmbeddingProvider, local_embeddings
from app.ai.base import AIProvider, EmbeddingResult, GenerationResult

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class FakeEmbedder:
    def __init__(self, vectors=None, error: Exception | None = None) -> None:
        self.calls: list[tuple[list[str], int]] = []
        self.vectors = vectors
        self.error = error

    def embed(self, documents, batch_size: int = 256):
        items = list(documents)
        self.calls.append((items, batch_size))
        if self.error is not None:
            raise self.error
        if self.vectors is not None:
            return [list(vector) for vector in self.vectors]
        return [[1.0, 2.0, 3.0] for _ in items]


class FakeChatProvider(AIProvider):
    provider_name = "nvidia"
    llm_model = "fake-chat"
    embed_model = "remote-embed"
    embedding_dim = 3

    def __init__(self) -> None:
        self.generate_calls: list[dict] = []
        self.closed = False

    def embed(self, texts, *, task="document") -> EmbeddingResult:  # pragma: no cover
        raise AssertionError("chat provider embed should not be called by the wrapper")

    def generate(self, system_prompt, user_prompt, **kwargs) -> GenerationResult:
        self.generate_calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, **kwargs}
        )
        return GenerationResult(text='{"answer": "ok"}', prompt_tokens=10, completion_tokens=4)

    def close(self) -> None:
        self.closed = True


def test_wrapper_adds_nomic_prefixes_delegates_generate_and_close() -> None:
    base = FakeChatProvider()
    embedder = FakeEmbedder()
    provider = FastEmbedEmbeddingProvider(
        base,
        model_name="nomic-ai/nomic-embed-text-v1.5-Q",
        embedding_dim=3,
        embedder=embedder,
    )
    assert provider.provider_name == "nvidia+fastembed"
    assert provider.llm_model == "fake-chat"
    assert provider.embed_model == "nomic-ai/nomic-embed-text-v1.5-Q"
    assert provider.embedding_dim == 3

    result = provider.embed(["doc one", "doc two"], task="document")
    assert result.vectors == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    assert result.prompt_tokens == 0
    assert embedder.calls[0] == (
        ["search_document: doc one", "search_document: doc two"],
        32,
    )

    provider.embed(["question"], task="query")
    assert embedder.calls[1] == (["search_query: question"], 32)

    empty = provider.embed([])
    assert empty.vectors == [] and empty.prompt_tokens == 0
    assert len(embedder.calls) == 2

    generation = provider.generate(
        "system",
        "user",
        json_schema=SCHEMA,
        max_tokens=123,
        temperature=0.0,
        seed=7,
        num_ctx=2048,
    )
    assert generation.text == '{"answer": "ok"}'
    assert base.generate_calls == [
        {
            "system_prompt": "system",
            "user_prompt": "user",
            "json_schema": SCHEMA,
            "max_tokens": 123,
            "temperature": 0.0,
            "seed": 7,
            "num_ctx": 2048,
        }
    ]
    provider.close()
    assert base.closed is True


def test_wrapper_non_nomic_model_keeps_raw_text() -> None:
    embedder = FakeEmbedder()
    provider = FastEmbedEmbeddingProvider(
        FakeChatProvider(),
        model_name="BAAI/bge-base-en-v1.5",
        embedding_dim=3,
        embedder=embedder,
    )
    provider.embed(["plain text"], task="query")
    assert embedder.calls[0][0] == ["plain text"]


def test_wrapper_validates_count_dimension_and_model_errors() -> None:
    bad_count = FastEmbedEmbeddingProvider(
        FakeChatProvider(),
        model_name="m",
        embedding_dim=3,
        embedder=FakeEmbedder(vectors=[[1.0, 2.0, 3.0]]),
    )
    with pytest.raises(AIProviderError, match="unexpected number of embeddings"):
        bad_count.embed(["a", "b"])

    bad_dim = FastEmbedEmbeddingProvider(
        FakeChatProvider(),
        model_name="m",
        embedding_dim=3,
        embedder=FakeEmbedder(vectors=[[1.0, 2.0]]),
    )
    with pytest.raises(AIProviderError, match="dimension mismatch"):
        bad_dim.embed(["a"])

    failing = FastEmbedEmbeddingProvider(
        FakeChatProvider(),
        model_name="m",
        embedding_dim=3,
        embedder=FakeEmbedder(error=RuntimeError("onnx exploded")),
    )
    with pytest.raises(AIProviderError, match="Local embedding model failed: onnx exploded"):
        failing.embed(["a"])


def test_loader_caches_model_and_wraps_load_errors(monkeypatch) -> None:
    local_embeddings._MODEL_CACHE.clear()
    created: list[dict] = []

    class FakeTextEmbedding:
        def __init__(self, *, model_name: str, cache_dir: str | None) -> None:
            created.append({"model_name": model_name, "cache_dir": cache_dir})

        def embed(self, documents, batch_size: int = 256):  # pragma: no cover
            return []

    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    first = local_embeddings._load_model("model-a", "cache-a")
    second = local_embeddings._load_model("model-a", "cache-a")
    assert first is second
    assert created == [{"model_name": "model-a", "cache_dir": "cache-a"}]

    def broken(*args, **kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(fastembed, "TextEmbedding", broken)
    with pytest.raises(AIProviderError, match="Could not load local embedding model 'model-b'"):
        local_embeddings._load_model("model-b", None)
    assert ("model-b", None) not in local_embeddings._MODEL_CACHE
    local_embeddings._MODEL_CACHE.clear()
