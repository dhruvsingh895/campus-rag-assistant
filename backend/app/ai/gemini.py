"""Google Gemini free-tier provider (used for the public deployment path).

NOTE: This path is covered by mocked unit tests only in this repo, because no Gemini API key
was available while building. All measured evaluation numbers use the local Ollama provider.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import httpx

from app.ai.base import AIProvider, AIProviderError, EmbeddingResult, GenerationResult

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_BATCH_SIZE = 100
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class GeminiProvider(AIProvider):
    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        llm_model: str,
        embed_model: str,
        embedding_dim: int,
        llm_timeout_seconds: float = 120.0,
        embed_timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise AIProviderError("GEMINI_API_KEY is required when AI_PROVIDER=gemini.")
        self._api_key = api_key
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.embedding_dim = embedding_dim
        self._llm_timeout = llm_timeout_seconds
        self._embed_timeout = embed_timeout_seconds
        timeout = httpx.Timeout(
            connect=5.0,
            read=max(llm_timeout_seconds, embed_timeout_seconds),
            write=30.0,
            pool=10.0,
        )
        self._client = client or httpx.Client(base_url=_GEMINI_BASE_URL, timeout=timeout)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(3):
            try:
                response = self._client.post(
                    path,
                    json=payload,
                    headers={"x-goog-api-key": self._api_key},
                    timeout=timeout,
                )
            except httpx.TimeoutException:
                last_error = "request timed out"
                response = None
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                response = None

            if response is not None:
                if response.status_code in _RETRYABLE_STATUS and attempt < 2:
                    retry_after = response.headers.get("retry-after")
                    delay = float(retry_after) if (retry_after or "").isdigit() else float(2**attempt)
                    time.sleep(min(delay, 8.0))
                    continue
                if response.status_code >= 400:
                    raise AIProviderError(
                        f"Gemini returned HTTP {response.status_code}: {response.text[:300]}"
                    )
                try:
                    data = response.json()
                except ValueError as exc:
                    raise AIProviderError("Gemini returned invalid JSON.") from exc
                if not isinstance(data, dict):
                    raise AIProviderError("Unexpected Gemini response shape.")
                return data

            if attempt < 2:
                time.sleep(float(2**attempt))
        raise AIProviderError(f"Gemini request failed after retries: {last_error}")

    def embed(
        self, texts: list[str], *, task: Literal["document", "query"] = "document"
    ) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], prompt_tokens=0)
        task_type = "RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.embed_model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                        "outputDimensionality": self.embedding_dim,
                    }
                    for text in batch
                ]
            }
            data = self._post(
                f"/models/{self.embed_model}:batchEmbedContents",
                payload,
                timeout=self._embed_timeout,
            )
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise AIProviderError("Gemini returned an unexpected number of embeddings.")
            for item in embeddings:
                values = item.get("values") if isinstance(item, dict) else None
                if not isinstance(values, list) or len(values) != self.embedding_dim:
                    raise AIProviderError(
                        f"Embedding dimension mismatch: expected {self.embedding_dim}."
                    )
                vectors.append([float(value) for value in values])
        # batchEmbedContents does not report token usage; prompt_tokens stays 0 (not estimated).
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
        # Gemini's JSON mode is reliable; we pass the schema in the system prompt instead of using
        # provider-specific schema dialect fields. The server validates the parsed result anyway.
        schema_instruction = (
            "\n\nReturn ONLY a JSON object matching this JSON Schema:\n"
            + json.dumps(json_schema, separators=(",", ":"))
        )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt + schema_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        data = self._post(f"/models/{self.llm_model}:generateContent", payload, timeout=self._llm_timeout)
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason", "unknown")
            raise AIProviderError(f"Gemini returned no candidates ({reason}).")
        first = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = (first.get("content") or {}).get("parts") or []
        text = "".join(
            part.get("text", "") for part in parts if isinstance(part, dict) and not part.get("thought")
        ).strip()
        if not text:
            raise AIProviderError(
                f"Gemini returned an empty response (finishReason={first.get('finishReason', 'unknown')})."
            )
        usage = data.get("usageMetadata") or {}
        return GenerationResult(
            text=text,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
        )
