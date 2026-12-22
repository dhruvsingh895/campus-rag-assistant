"""Provider-agnostic interfaces for chat generation and embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    prompt_tokens: int = 0


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AIProviderError(RuntimeError):
    """The upstream AI provider failed or returned an unusable response."""


class AIProvider(ABC):
    """Both the local Ollama stack and the Gemini free-tier API implement this."""

    provider_name: str
    llm_model: str
    embed_model: str
    embedding_dim: int

    @abstractmethod
    def embed(
        self, texts: list[str], *, task: Literal["document", "query"] = "document"
    ) -> EmbeddingResult:
        """Embed a batch of texts. 'task' lets providers that support it add retrieval prefixes."""

    @abstractmethod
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
        """Generate a JSON response constrained by json_schema."""
