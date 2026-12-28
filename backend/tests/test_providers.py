"""Provider tests using httpx.MockTransport (no network; covers Ollama, Gemini + NVIDIA adapters)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.ai import (
    AIProviderError,
    FastEmbedEmbeddingProvider,
    GeminiProvider,
    NvidiaProvider,
    OllamaProvider,
    build_provider,
)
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


def _nvidia(handler, **kwargs) -> NvidiaProvider:
    client = httpx.Client(
        base_url="https://nvidia.test/v1", transport=httpx.MockTransport(handler)
    )
    defaults = {
        "api_key": "test-key",
        "llm_model": "qwen/qwen4-35b-a3b",
        "embed_model": "nvidia/nemotron-3.5-embed-1b",
        "embedding_dim": 3,
    }
    defaults.update(kwargs)
    return NvidiaProvider(client=client, **defaults)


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


def test_ollama_uses_configured_llm_and_embed_timeouts() -> None:
    seen: dict[str, float] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.extensions["timeout"]["read"]
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]]})
        return httpx.Response(200, json={"message": {"content": '{"answer": "ok"}'}})

    provider = _ollama(handler, llm_timeout_seconds=9.5, embed_timeout_seconds=4.25)
    provider.embed(["x"])
    provider.generate(
        "s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=2048
    )
    assert seen == {"/api/embed": 4.25, "/api/chat": 9.5}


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


def test_gemini_uses_configured_llm_and_embed_timeouts() -> None:
    seen: dict[str, float] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.extensions["timeout"]["read"]
        if request.url.path.endswith(":batchEmbedContents"):
            return httpx.Response(
                200, json={"embeddings": [{"values": [0.1, 0.2, 0.3]}]}
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"answer": "ok"}'}]}}]},
        )

    provider = _gemini(handler, llm_timeout_seconds=8.0, embed_timeout_seconds=3.0)
    provider.embed(["x"])
    provider.generate(
        "s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=2048
    )
    assert seen == {
        "/v1beta/models/gemini-embedding-001:batchEmbedContents": 3.0,
        "/v1beta/models/gemini-2.5-flash-lite:generateContent": 8.0,
    }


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


# --------------------------------------------------------------------------- NVIDIA NIM


def test_nvidia_embed_payload_and_vectors() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [0.5, 0.25, 0.1]}
                    for index in range(len(payload["input"]))
                ],
                "usage": {"prompt_tokens": len(payload["input"]) * 4},
            },
        )

    provider = _nvidia(handler)
    result = provider.embed(["doc one", "doc two"], task="document")
    assert result.vectors == [[0.5, 0.25, 0.1], [0.5, 0.25, 0.1]]
    assert result.prompt_tokens == 8
    first = seen[0]
    assert first["model"] == "nvidia/nemotron-3.5-embed-1b"
    assert first["input"] == ["doc one", "doc two"]
    assert first["input_type"] == "passage"
    assert first["modality"] == "text"
    assert first["embedding_type"] == "float"
    assert first["encoding_format"] == "float"
    assert first["dimensions"] == 3
    assert first["truncate"] == "END"

    provider.embed(["query"], task="query")
    assert seen[1]["input_type"] == "query"


def test_nvidia_embed_batches_requests_and_tolerates_missing_usage() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(len(payload["input"]))
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.1, 0.2, 0.3]} for _ in payload["input"]]},
        )

    provider = _nvidia(handler)
    result = provider.embed([f"text {i}" for i in range(70)])
    assert calls == [32, 32, 6]
    assert len(result.vectors) == 70
    assert result.prompt_tokens == 0


def test_nvidia_embed_empty_input_skips_network() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("network should not be called")

    result = _nvidia(handler).embed([])
    assert result.vectors == [] and result.prompt_tokens == 0


def test_nvidia_embed_rejects_dimension_mismatch_and_bad_count() -> None:
    provider = _nvidia(lambda request: httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]}))
    with pytest.raises(AIProviderError, match="dimension mismatch"):
        provider.embed(["x"])

    provider = _nvidia(
        lambda request: httpx.Response(200, json={"data": [{"embedding": "not-a-list"}]})
    )
    with pytest.raises(AIProviderError, match="dimension mismatch"):
        provider.embed(["x"])

    provider = _nvidia(lambda request: httpx.Response(200, json={"data": []}))
    with pytest.raises(AIProviderError, match="unexpected number of embeddings"):
        provider.embed(["x"])


def test_nvidia_requires_api_key() -> None:
    with pytest.raises(AIProviderError, match="NVIDIA_API_KEY"):
        _nvidia(lambda request: httpx.Response(200), api_key="")


def test_nvidia_generate_payload_and_response() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": ' {"answer": "ok"} '},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 123, "completion_tokens": 45},
            },
        )

    provider = _nvidia(handler)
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
    assert payload["model"] == "qwen/qwen4-35b-a3b"
    system_content = payload["messages"][0]["content"]
    assert payload["messages"][0]["role"] == "system"
    assert system_content.startswith("system rules")
    assert "JSON Schema" in system_content and '"answer"' in system_content
    assert payload["messages"][1] == {"role": "user", "content": "user question"}
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 256
    assert payload["seed"] == 42
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_nvidia_generate_can_enable_thinking() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"answer": "ok"}'}}]}
        )

    provider = _nvidia(handler, disable_thinking=False)
    result = provider.generate(
        "s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=2048
    )
    assert result.text == '{"answer": "ok"}'
    assert result.prompt_tokens == 0 and result.completion_tokens == 0
    assert "chat_template_kwargs" not in seen[0]


def test_nvidia_generate_error_paths() -> None:
    no_choices = _nvidia(lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(AIProviderError, match="no choices"):
        no_choices.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)

    empty = _nvidia(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "  "}, "finish_reason": "length"},
                ]
            },
        )
    )
    with pytest.raises(AIProviderError, match="empty response \\(finish_reason=length\\)"):
        empty.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)

    bad_choice = _nvidia(lambda request: httpx.Response(200, json={"choices": ["not-an-object"]}))
    with pytest.raises(AIProviderError, match="empty response \\(finish_reason=unknown\\)"):
        bad_choice.generate("s", "u", json_schema=SCHEMA, max_tokens=10, temperature=0, seed=1, num_ctx=1)


def test_nvidia_retries_on_429_then_succeeds(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.ai.nvidia.time.sleep", lambda seconds: sleeps.append(seconds))
    responses = [
        httpx.Response(429, headers={"retry-after": "1"}, text="rate limited"),
        httpx.Response(503, text="unavailable"),
        httpx.Response(200, json={"data": [{"embedding": [1.0, 2.0, 3.0]}]}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    result = _nvidia(handler).embed(["x"])
    assert result.vectors == [[1.0, 2.0, 3.0]]
    assert sleeps == [1.0, 2.0]


def test_nvidia_retries_timeouts_then_succeeds(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.ai.nvidia.time.sleep", lambda seconds: sleeps.append(seconds))
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("too slow")
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 2.0, 3.0]}]})

    result = _nvidia(handler).embed(["x"])
    assert result.vectors == [[1.0, 2.0, 3.0]]
    assert calls["n"] == 2
    assert sleeps == [1.0]


def test_nvidia_gives_up_after_retries_and_reports_errors(monkeypatch) -> None:
    monkeypatch.setattr("app.ai.nvidia.time.sleep", lambda seconds: None)
    calls = {"n": 0}

    def always_503(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="overloaded")

    with pytest.raises(AIProviderError, match="HTTP 503"):
        _nvidia(always_503).embed(["x"])
    assert calls["n"] == 3

    def network_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns failure")

    with pytest.raises(AIProviderError, match="failed after retries: network error"):
        _nvidia(network_error).embed(["x"])


def test_nvidia_http_and_shape_errors_become_provider_errors() -> None:
    with pytest.raises(AIProviderError, match="HTTP 401"):
        _nvidia(lambda request: httpx.Response(401, text="bad key")).embed(["x"])

    with pytest.raises(AIProviderError, match="invalid JSON"):
        _nvidia(lambda request: httpx.Response(200, text="not json")).embed(["x"])

    with pytest.raises(AIProviderError, match="Unexpected NVIDIA response shape"):
        _nvidia(lambda request: httpx.Response(200, json=["not", "an", "object"])).embed(["x"])


# --------------------------------------------------------------------------- factory


def test_build_provider_selects_provider_from_settings() -> None:
    ollama_settings = Settings(
        _env_file=None,
        ai_provider="ollama",
        app_env="development",
    )
    ollama = build_provider(ollama_settings)
    assert isinstance(ollama, OllamaProvider) and isinstance(ollama, AIProvider)
    assert ollama.llm_model == "qwen3:4b"
    assert ollama.disable_thinking is True
    ollama.close()

    with pytest.raises(AIProviderError, match="GEMINI_API_KEY"):
        build_provider(
            Settings(_env_file=None, ai_provider="gemini", gemini_api_key="")
        )
    gemini = build_provider(
        Settings(_env_file=None, ai_provider="gemini", gemini_api_key="k")
    )
    assert isinstance(gemini, GeminiProvider) and gemini.llm_model == "gemini-2.5-flash-lite"
    gemini.close()

    with pytest.raises(AIProviderError, match="NVIDIA_API_KEY"):
        build_provider(
            Settings(_env_file=None, ai_provider="nvidia", nvidia_api_key="")
        )
    nvidia = build_provider(
        Settings(_env_file=None, ai_provider="nvidia", nvidia_api_key="nv-test")
    )
    assert isinstance(nvidia, NvidiaProvider) and isinstance(nvidia, AIProvider)
    assert nvidia.llm_model == "qwen/qwen4-35b-a3b"
    assert nvidia.embed_model == "nvidia/nemotron-3.5-embed-1b"
    assert nvidia.embedding_dim == 768
    assert nvidia.disable_thinking is True
    nvidia.close()

    local_embed = build_provider(
        Settings(
            _env_file=None,
            ai_provider="nvidia",
            nvidia_api_key="nv-test",
            embedding_backend="fastembed",
        )
    )
    assert isinstance(local_embed, FastEmbedEmbeddingProvider)
    assert isinstance(local_embed, AIProvider)
    assert local_embed.provider_name == "nvidia+fastembed"
    assert local_embed.llm_model == "qwen/qwen4-35b-a3b"
    assert local_embed.embed_model == "nomic-ai/nomic-embed-text-v1.5-Q"
    assert local_embed.embedding_dim == 768
    local_embed.close()


def test_build_provider_passes_configured_timeouts_to_all_providers() -> None:
    ollama_settings = Settings(
        _env_file=None,
        ai_provider="ollama",
        llm_timeout_seconds=33.0,
        embed_timeout_seconds=11.0,
    )
    ollama = build_provider(ollama_settings)
    assert ollama._llm_timeout == 33.0 and ollama._embed_timeout == 11.0
    ollama.close()

    gemini = build_provider(
        Settings(
            _env_file=None,
            ai_provider="gemini",
            gemini_api_key="k",
            llm_timeout_seconds=34.0,
            embed_timeout_seconds=12.0,
        )
    )
    assert isinstance(gemini, GeminiProvider)
    assert gemini._llm_timeout == 34.0 and gemini._embed_timeout == 12.0
    gemini.close()

    nvidia = build_provider(
        Settings(
            _env_file=None,
            ai_provider="nvidia",
            nvidia_api_key="nv-test",
            llm_timeout_seconds=35.0,
            embed_timeout_seconds=13.0,
        )
    )
    assert isinstance(nvidia, NvidiaProvider)
    assert nvidia._llm_timeout == 35.0 and nvidia._embed_timeout == 13.0
    nvidia.close()
