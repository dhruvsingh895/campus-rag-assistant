"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Depends

from app.ai import AIProvider, get_ai_provider
from app.config import Settings, get_settings
from app.reranker import Reranker, get_reranker


def get_optional_reranker(
    settings: Settings = Depends(get_settings),
) -> Reranker | None:
    """Lazily load the local cross-encoder only when reranking is enabled."""
    if not settings.rerank_enabled:
        return None
    return get_reranker(settings.rerank_model)


__all__ = ["AIProvider", "get_ai_provider", "get_optional_reranker"]
