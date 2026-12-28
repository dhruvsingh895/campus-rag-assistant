"""Local Ollama provider: qwen3:4b for generation and nomic-embed-text for embeddings."""

from __future__ import annotations

from typing import Any, Literal

import httpx

from app.ai.base import AIProvider, AIProviderError, EmbeddingResult, GenerationResult

_EMBED_BATCH_SIZE = 32


class OllamaProvider(AIProvider):
    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        llm_model: str,
        embed_model: str,
        embedding_dim: int,
        llm_timeout_seconds: float = 120.0,
        embed_timeout_seconds: float = 60.0,
        disable_thinking: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.embedding_dim = embedding_dim
        self._llm_timeout = llm_timeout_seconds
        self._embed_timeout = embed_timeout_seconds
        # Thinking models (qwen3, deepseek-r1, ...) otherwise spend the output budget on hidden
        # reasoning. JSON-schema decoding already constrains the visible answer.
        self.disable_thinking = disable_thinking
        timeout = httpx.Timeout(
            connect=5.0, read=max(llm_timeout_seconds, embed_timeout_seconds), write=30.0, pool=10.0
        )
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise AIProviderError(f"Ollama timed out on {path}.") from exc
        except httpx.HTTPError as exc:
            raise AIProviderError(f"Could not reach Ollama at {self._client.base_url}: {exc}") from exc
        if response.status_code >= 400:
            snippet = response.text[:300]
            raise AIProviderError(f"Ollama returned HTTP {response.status_code} on {path}: {snippet}")
        try:
            data = response.json()
        except ValueError as exc:
            raise AIProviderError(f"Ollama returned invalid JSON on {path}.") from exc
        if not isinstance(data, dict):
            raise AIProviderError(f"Unexpected Ollama response shape on {path}.")
        return data

    def embed(
        self, texts: list[str], *, task: Literal["document", "query"] = "document"
    ) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], prompt_tokens=0)
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            data = self._post(
                "/api/embed",
                {"model": self.embed_model, "input": batch, "truncate": True},
                timeout=self._embed_timeout,
            )
            batch_vectors = data.get("embeddings")
            if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
                raise AIProviderError("Ollama returned an unexpected number of embeddings.")
            for vector in batch_vectors:
                if not isinstance(vector, list) or len(vector) != self.embedding_dim:
                    got = len(vector) if isinstance(vector, list) else type(vector).__name__
                    raise AIProviderError(
                        f"Embedding dimension mismatch: expected {self.embedding_dim}, got {got}. "
                        "Check OLLAMA_EMBED_MODEL / EMBEDDING_DIM."
                    )
                vectors.append([float(value) for value in vector])
            tokens += int(data.get("prompt_eval_count") or 0)
        return EmbeddingResult(vectors=vectors, prompt_tokens=tokens)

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
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": json_schema,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_ctx": num_ctx,
                "num_predict": max_tokens,
            },
        }
        if self.disable_thinking:
            payload["think"] = False
        data = self._post("/api/chat", payload, timeout=self._llm_timeout)
        message = data.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise AIProviderError("Ollama returned an empty response.")
        return GenerationResult(
            text=content,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )
