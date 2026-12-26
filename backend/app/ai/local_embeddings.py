"""Local FastEmbed (ONNX) embeddings wrapper for any chat provider.

Opt-in via ``EMBEDDING_BACKEND=fastembed``. It keeps the chat provider unchanged and replaces
only embeddings with a local CPU model (default: ``nomic-ai/nomic-embed-text-v1.5-Q``, 768 dims).
This is useful when a hosted provider's embedding endpoint is rate-limited or degraded, or when
running the backend on a CPU-only host. After the model is cached, embedding makes no API calls
and needs no API key.
"""

from __future__ import annotations

import threading
from typing import Any, Literal

from app.ai.base import AIProvider, AIProviderError, EmbeddingResult, GenerationResult

_LOAD_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}


def _load_model(model_name: str, cache_dir: str | None) -> Any:
    """Load and cache a FastEmbed TextEmbedding model (thread-safe, lazy)."""
    key = (model_name, cache_dir)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    with _LOAD_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            from fastembed import TextEmbedding
        except Exception as exc:  # pragma: no cover - dependency is pinned in requirements.txt
            raise AIProviderError(
                "fastembed is not installed (required for EMBEDDING_BACKEND=fastembed)."
            ) from exc
        try:
            model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        except Exception as exc:
            raise AIProviderError(
                f"Could not load local embedding model {model_name!r}: {exc}"
            ) from exc
        _MODEL_CACHE[key] = model
        return model


def _apply_task_prefix(
    texts: list[str], model_name: str, task: Literal["document", "query"]
) -> list[str]:
    """Nomic embedding models require task prefixes; other FastEmbed models use raw text."""
    if "nomic-embed" not in model_name.lower():
        return texts
    prefix = "search_query: " if task == "query" else "search_document: "
    return [prefix + text for text in texts]


class FastEmbedEmbeddingProvider(AIProvider):
    """Wrap a chat provider and serve embeddings from a local FastEmbed ONNX model."""

    def __init__(
        self,
        base: AIProvider,
        *,
        model_name: str,
        embedding_dim: int,
        cache_dir: str | None = None,
        embedder: Any | None = None,
    ) -> None:
        self._base = base
        self.provider_name = f"{base.provider_name}+fastembed"
        self.llm_model = base.llm_model
        self.embed_model = model_name
        self.embedding_dim = embedding_dim
        self._cache_dir = cache_dir
        self._embedder = embedder

    def close(self) -> None:
        close = getattr(self._base, "close", None)
        if callable(close):
            close()

    def embed(
        self, texts: list[str], *, task: Literal["document", "query"] = "document"
    ) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], prompt_tokens=0)
        embedder = self._embedder or _load_model(self.embed_model, self._cache_dir)
        prepared = _apply_task_prefix(list(texts), self.embed_model, task)
        try:
            raw_vectors = list(embedder.embed(prepared, batch_size=32))
        except Exception as exc:
            raise AIProviderError(f"Local embedding model failed: {exc}") from exc
        if len(raw_vectors) != len(texts):
            raise AIProviderError(
                "Local embedding model returned an unexpected number of embeddings."
            )
        vectors: list[list[float]] = []
        for vector in raw_vectors:
            values = [float(value) for value in vector]
            if len(values) != self.embedding_dim:
                raise AIProviderError(
                    f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(values)}. "
                    "Check FASTEMBED_EMBED_MODEL / EMBEDDING_DIM."
                )
            vectors.append(values)
        # FastEmbed does not report token usage; report 0 rather than estimating.
        return EmbeddingResult(vectors=vectors, prompt_tokens=0)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any],
        max_tokens: int,
        temperature: float,
        seed: int,
        num_ctx: int,
    ) -> GenerationResult:
        return self._base.generate(
            system_prompt,
            user_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            num_ctx=num_ctx,
        )
