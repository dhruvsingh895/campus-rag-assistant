"""NVIDIA NIM (OpenAI-compatible API) provider.

Chat uses NVIDIA's hosted NIM endpoint with JSON mode and thinking disabled for fast, strict
answers. Embeddings request the database's 768 dimensions from a dynamic-dimension embedding
model so the existing vector(768) schema and citation validation stay unchanged. The API key is
only sent in the Authorization header and is never logged.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import httpx

from app.ai.base import AIProvider, AIProviderError, EmbeddingResult, GenerationResult

_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_EMBED_BATCH_SIZE = 32
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class NvidiaProvider(AIProvider):
    provider_name = "nvidia"

    def __init__(
        self,
        *,
        api_key: str,
        llm_model: str,
        embed_model: str,
        embedding_dim: int,
        base_url: str = _NVIDIA_BASE_URL,
        llm_timeout_seconds: float = 120.0,
        embed_timeout_seconds: float = 60.0,
        disable_thinking: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise AIProviderError("NVIDIA_API_KEY is required when AI_PROVIDER=nvidia.")
        self._api_key = api_key
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.embedding_dim = embedding_dim
        self.disable_thinking = disable_thinking
        self._llm_timeout = llm_timeout_seconds
        self._embed_timeout = embed_timeout_seconds
        timeout = httpx.Timeout(
            connect=5.0, read=max(llm_timeout_seconds, embed_timeout_seconds), write=30.0, pool=10.0
        )
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        last_error = "unknown error"
        for attempt in range(3):
            try:
                response = self._client.post(path, json=payload, headers=headers, timeout=timeout)
            except httpx.TimeoutException:
                last_error = "request timed out"
                response = None
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                response = None

            if response is not None:
                if response.status_code in _RETRYABLE_STATUS and attempt < 2:
                    retry_after = response.headers.get("retry-after")
                    delay = (
                        float(retry_after)
                        if (retry_after or "").isdigit()
                        else float(2**attempt)
                    )
                    time.sleep(min(delay, 8.0))
                    continue
                if response.status_code >= 400:
                    raise AIProviderError(
                        f"NVIDIA returned HTTP {response.status_code}: {response.text[:300]}"
                    )
                try:
                    data = response.json()
                except ValueError as exc:
                    raise AIProviderError("NVIDIA returned invalid JSON.") from exc
                if not isinstance(data, dict):
                    raise AIProviderError("Unexpected NVIDIA response shape.")
                return data

            if attempt < 2:
                time.sleep(float(2**attempt))
        raise AIProviderError(f"NVIDIA request failed after retries: {last_error}")

    def embed(
        self, texts: list[str], *, task: Literal["document", "query"] = "document"
    ) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], prompt_tokens=0)
        input_type = "passage" if task == "document" else "query"
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            payload = {
                "model": self.embed_model,
                "input": batch,
                "input_type": input_type,
                "modality": "text",
                "embedding_type": "float",
                "encoding_format": "float",
                "dimensions": self.embedding_dim,
                "truncate": "END",
            }
            data = self._post("/embeddings", payload, timeout=self._embed_timeout)
            items = data.get("data")
            if not isinstance(items, list) or len(items) != len(batch):
                raise AIProviderError("NVIDIA returned an unexpected number of embeddings.")
            for item in items:
                values = item.get("embedding") if isinstance(item, dict) else None
                if not isinstance(values, list) or len(values) != self.embedding_dim:
                    got = len(values) if isinstance(values, list) else type(values).__name__
                    raise AIProviderError(
                        f"Embedding dimension mismatch: expected {self.embedding_dim}, got {got}. "
                        "Check NVIDIA_EMBED_MODEL / EMBEDDING_DIM (and that the model supports "
                        "the requested dimensions)."
                    )
                vectors.append([float(value) for value in values])
            usage = data.get("usage")
            if isinstance(usage, dict):
                tokens += int(usage.get("prompt_tokens") or 0)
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
        # NIM exposes OpenAI-style JSON mode (not Ollama's schema dialect), so put the schema
        # in the system prompt and rely on the server-side parser/validator for strict checks.
        # num_ctx is intentionally unused: hosted NIM models have fixed large context windows.
        schema_instruction = (
            "\n\nReturn ONLY a JSON object matching this JSON Schema:\n"
            + json.dumps(json_schema, separators=(",", ":"))
        )
        payload: dict[str, Any] = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt + schema_instruction},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        data = self._post("/chat/completions", payload, timeout=self._llm_timeout)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIProviderError("NVIDIA returned no choices.")
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            reason = first.get("finish_reason", "unknown")
            raise AIProviderError(f"NVIDIA returned an empty response (finish_reason={reason}).")
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        return GenerationResult(
            text=content.strip(),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
