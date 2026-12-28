"""AI provider factory (selected with AI_PROVIDER)."""

from __future__ import annotations

from functools import lru_cache

from app.ai.base import AIProvider, AIProviderError, EmbeddingResult, GenerationResult
from app.ai.gemini import GeminiProvider
from app.ai.local_embeddings import FastEmbedEmbeddingProvider
from app.ai.nvidia import NvidiaProvider
from app.ai.ollama import OllamaProvider
from app.config import Settings, get_settings


def _build_chat_provider(settings: Settings) -> AIProvider:
    if settings.ai_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            llm_model=settings.ollama_llm_model,
            embed_model=settings.ollama_embed_model,
            embedding_dim=settings.embedding_dim,
            llm_timeout_seconds=settings.llm_timeout_seconds,
            embed_timeout_seconds=settings.embed_timeout_seconds,
            disable_thinking=settings.ollama_disable_thinking,
        )
    if settings.ai_provider == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            llm_model=settings.gemini_llm_model,
            embed_model=settings.gemini_embed_model,
            embedding_dim=settings.embedding_dim,
            llm_timeout_seconds=settings.llm_timeout_seconds,
            embed_timeout_seconds=settings.embed_timeout_seconds,
        )
    if settings.ai_provider == "nvidia":
        return NvidiaProvider(
            api_key=settings.nvidia_api_key,
            base_url=settings.nvidia_base_url,
            llm_model=settings.nvidia_llm_model,
            embed_model=settings.nvidia_embed_model,
            embedding_dim=settings.embedding_dim,
            llm_timeout_seconds=settings.llm_timeout_seconds,
            embed_timeout_seconds=settings.embed_timeout_seconds,
            disable_thinking=settings.nvidia_disable_thinking,
        )
    raise AIProviderError(f"Unsupported AI_PROVIDER: {settings.ai_provider!r}")


def build_provider(settings: Settings) -> AIProvider:
    """Construct a fresh provider from settings (used by evaluation scripts and tests)."""
    provider = _build_chat_provider(settings)
    if settings.embedding_backend == "fastembed":
        return FastEmbedEmbeddingProvider(
            provider,
            model_name=settings.fastembed_embed_model,
            embedding_dim=settings.embedding_dim,
            cache_dir=settings.fastembed_cache_path or None,
        )
    return provider


@lru_cache(maxsize=1)
def get_ai_provider() -> AIProvider:
    """FastAPI dependency (tests override this with a fake provider)."""
    return build_provider(get_settings())


__all__ = [
    "AIProvider",
    "AIProviderError",
    "EmbeddingResult",
    "FastEmbedEmbeddingProvider",
    "GenerationResult",
    "GeminiProvider",
    "NvidiaProvider",
    "OllamaProvider",
    "build_provider",
    "get_ai_provider",
]
