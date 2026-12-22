"""Provider tests using httpx.MockTransport (no network, covers Ollama + Gemini adapters)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.ai import AIProviderError, GeminiProvider, OllamaProvider, build_provider
from app.ai.base import AIProvider
from app.config import Settings

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def _ollama(handler, **kwargs) -> OllamaProvider:
    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    defaults = {
        "base_url": "http://ollama.test",
        "llm_model": "qwen3:4b",
        "embed_model": "nomic-embed-text",
        "embedding_dim": 3,
    }
    defaults.update(kwargs)
    return OllamaProvider(client=client, **defaults)


def _gemini(handler, **kwargs) -> GeminiProvider:
    client = httpx.Client(
        base_url="https://gemini.test/v1beta", transport=httpx.MockTransport(handler)
    )
    defaults = {
        "api_key": "test-key",
        "llm_model": "gemini-2.5-flash-lite",
        "embed_model": "gemini-embedding-001",
        "embedding_dim": 3,
    }
    defaults.update(kwargs)
    return GeminiProvider(client=client, **defaults)


# --------------------------------------------------------------------------- Ollama


def test_ollama_embed_sends_expected_payload_and_parses_vectors() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append({"path": request.url.path, "payload": payload})
        assert request.url.path == "/api/embed"
        assert payload["model"] == "nomic-embed-text"
        assert payload["truncate"] is True
        return httpx.Response(
            200,
            json={
                "embeddings": [[1.0, 0.0, 0.0] for _ in payload["input"]],
                "prompt_eval_count": 7,
            },
        )

    provider = _ollama(handler)
    result = provider.embed(["alpha", "beta"], task="document")
    assert result.vectors == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert result.prompt_tokens == 7
    assert seen[0]["payload"]["input"] == ["alpha", "beta"]


def test_ollama_embed_batches_requests() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(len(payload["input"]))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(payload["input"])})

    provider = _ollama(handler)
    result = provider.embed([f"text {i}" for i in range(70)])
    assert calls == [32, 32, 6]
    assert len(result.vectors) == 70


def test_ollama_embed_empty_input_skips_network() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("network should not be called")

    result = _ollama(handler).embed([])
    assert result.vectors == [] and result.prompt_tokens == 0


def test_ollama_embed_rejects_dimension_mismatch_and_bad_count() -> None:
    provider = _ollama(lambda request: httpx.Response(200, json={"embeddings": [[0.1, 0.2]]}))
    with pytest.raises(AIProviderError, match="dimension mismatch"):
        provider.embed(["x"])

    provider = _ollama(lambda request: httpx.Response(200, json={"embeddings": []}))
    with pytest.raises(AIProviderError, match="unexpected number of embeddings"):
        provider.embed(["x"])


def test_ollama_errors_become_provider_errors() -> None:
    def http_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(AIProviderError, match="HTTP 500"):
        _ollama(http_500).embed(["x"])

    def invalid_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    with pytest.raises(AIProviderError, match="invalid JSON"):
        _ollama(invalid_json).embed(["x"])

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(AIProviderError, match="Could not reach Ollama"):
        _ollama(unreachable).embed(["x"])

    def read_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    with pytest.raises(AIProviderError, match="timed out"):
        _ollama(read_timeout).embed(["x"])


def test_ollama_generate_payload_and_response() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                "prompt_eval_count": 123,
                "eval_count": 45,
            },
        )

    provider = _ollama(handler)
    result = provider.generate(
        "system rules",
        "user question",
        json_schema=SCHEMA,
        max_tokens=256,
        temperature=0.0,
        seed=42,
        num_ctx=4096,
    )
    assert result.text == '{"answer": "ok"}'
    assert result.prompt_tokens == 123 and result.completion_tokens == 45
    payload = seen[0]
    assert payload["model"] == "qwen3:4b"
    assert payload["stream"] is False and payload["think"] is False
    assert payload["format"] == SCHEMA
    assert payload["keep_alive"] == "15m"
    assert payload["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 256}
    assert payload["messages"] == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "user question"},
    ]


def test_ollama_generate_can_enable_thinking() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"answer": "ok"}'}})

    provider = _ollama(handler, disable_thinking=False)
    provider.generate(
        "s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=2048
    )
    assert "think" not in seen[0]


def test_ollama_generate_rejects_empty_content() -> None:
    provider = _ollama(lambda request: httpx.Response(200, json={"message": {"content": "  "}}))
    with pytest.raises(AIProviderError, match="empty response"):
        provider.generate(
            "s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=2048
        )


# --------------------------------------------------------------------------- Gemini


def test_gemini_embed_payload_and_vectors() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        payload = json.loads(request.content)
        seen.append({"path": request.url.path, "payload": payload})
        return httpx.Response(
            200, json={"embeddings": [{"values": [0.5, 0.5, 0.5]} for _ in payload["requests"]]}
        )

    provider = _gemini(handler)
    result = provider.embed(["doc one", "doc two"], task="document")
    assert result.vectors == [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
    assert result.prompt_tokens == 0  # batchEmbedContents reports no usage; never estimated
    call = seen[0]
    assert call["path"] == "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    first = call["payload"]["requests"][0]
    assert first["model"] == "models/gemini-embedding-001"
    assert first["taskType"] == "RETRIEVAL_DOCUMENT"
    assert first["outputDimensionality"] == 3
    assert first["content"] == {"parts": [{"text": "doc one"}]}

    provider.embed(["query"], task="query")
    assert seen[1]["payload"]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_gemini_embed_rejects_bad_responses() -> None:
    provider = _gemini(lambda request: httpx.Response(200, json={"embeddings": [{"values": [1.0]}]}))
    with pytest.raises(AIProviderError, match="dimension mismatch"):
        provider.embed(["x"])

    provider = _gemini(lambda request: httpx.Response(200, json={"embeddings": []}))
    with pytest.raises(AIProviderError, match="unexpected number of embeddings"):
        provider.embed(["x"])

    assert _gemini(lambda request: httpx.Response(500)).embed([]).vectors == []


def test_gemini_requires_api_key() -> None:
    with pytest.raises(AIProviderError, match="GEMINI_API_KEY"):
        _gemini(lambda request: httpx.Response(200), api_key="")


def test_gemini_generate_parses_text_usage_and_skips_thoughts() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"path": request.url.path, "payload": json.loads(request.content)})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "hidden reasoning", "thought": True},
                                {"text": '{"answerable": false'},
                                {"text": ', "answer": "x", "citations": []}'},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 210, "candidatesTokenCount": 33},
            },
        )

    provider = _gemini(handler)
    result = provider.generate(
        "system rules",
        "user prompt",
        json_schema=SCHEMA,
        max_tokens=300,
        temperature=0.0,
        seed=7,
        num_ctx=8192,
    )
    assert result.text == '{"answerable": false, "answer": "x", "citations": []}'
    assert result.prompt_tokens == 210 and result.completion_tokens == 33
    call = seen[0]
    assert call["path"] == "/v1beta/models/gemini-2.5-flash-lite:generateContent"
    payload = call["payload"]
    assert payload["systemInstruction"]["parts"][0]["text"].startswith("system rules")
    assert "JSON Schema" in payload["systemInstruction"]["parts"][0]["text"]
    assert payload["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 300,
        "responseMimeType": "application/json",
    }
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "user prompt"}]}]


def test_gemini_retries_on_429_then_succeeds(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.ai.gemini.time.sleep", lambda seconds: sleeps.append(seconds))
    responses = [
        httpx.Response(429, headers={"retry-after": "1"}, text="rate limited"),
        httpx.Response(503, text="unavailable"),
        httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0, 3.0]}]}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    result = _gemini(handler).embed(["x"])
    assert result.vectors == [[1.0, 2.0, 3.0]]
    assert sleeps == [1.0, 2.0]


def test_gemini_gives_up_after_retries_and_reports_errors(monkeypatch) -> None:
    monkeypatch.setattr("app.ai.gemini.time.sleep", lambda seconds: None)
    calls = {"n": 0}

    def always_503(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="overloaded")

    with pytest.raises(AIProviderError, match="HTTP 503"):
        _gemini(always_503).embed(["x"])
    assert calls["n"] == 3


def test_gemini_generate_error_paths(monkeypatch) -> None:
    monkeypatch.setattr("app.ai.gemini.time.sleep", lambda seconds: None)

    blocked = _gemini(
        lambda request: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    )
    with pytest.raises(AIProviderError, match="no candidates \\(SAFETY\\)"):
        blocked.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)

    empty = _gemini(
        lambda request: httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "thinking", "thought": True}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ]
            },
        )
    )
    with pytest.raises(AIProviderError, match="empty response \\(finishReason=MAX_TOKENS\\)"):
        empty.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)

    invalid = _gemini(lambda request: httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(AIProviderError, match="invalid JSON"):
        invalid.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)


def test_gemini_network_errors_are_retried(monkeypatch) -> None:
    monkeypatch.setattr("app.ai.gemini.time.sleep", lambda seconds: None)

    def network_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns failure")

    with pytest.raises(AIProviderError, match="failed after retries"):
        _gemini(network_error).embed(["x"])


# --------------------------------------------------------------------------- factory


def test_build_provider_selects_provider_from_settings() -> None:
    ollama_settings = Settings(
        _env_file=None,
        ai_provider="ollama",
        admin_api_key="x" * 30,
        app_env="development",
    )
    ollama = build_provider(ollama_settings)
    assert isinstance(ollama, OllamaProvider) and isinstance(ollama, AIProvider)
    assert ollama.llm_model == "qwen3:4b"
    assert ollama.disable_thinking is True
    ollama.close()

    with pytest.raises(AIProviderError, match="GEMINI_API_KEY"):
        build_provider(
            Settings(_env_file=None, ai_provider="gemini", gemini_api_key="", admin_api_key="x" * 30)
        )
    gemini = build_provider(
        Settings(_env_file=None, ai_provider="gemini", gemini_api_key="k", admin_api_key="x" * 30)
    )
    assert isinstance(gemini, GeminiProvider) and gemini.llm_model == "gemini-2.5-flash-lite"
    gemini.close()
