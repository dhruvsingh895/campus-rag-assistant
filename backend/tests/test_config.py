"""Settings validation and structured logging tests."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import JsonFormatter


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_defaults_match_local_ollama_stack() -> None:
    # Compare against declared field defaults so test-run env overrides (see conftest) don't leak in.
    fields = Settings.model_fields
    expected = {
        "ai_provider": "ollama",
        "ollama_llm_model": "qwen3:4b",
        "ollama_embed_model": "nomic-embed-text",
        "ollama_disable_thinking": True,
        "embedding_dim": 768,
        "chunk_size_tokens": 300,
        "chunk_overlap_tokens": 40,
        "top_k": 5,
        "retrieval_mode": "dense",
        "rerank_enabled": False,
        "rate_limit_enabled": True,
        "trust_proxy_headers": False,
        "max_upload_mb": 10,
        "gemini_llm_model": "gemini-2.5-flash-lite",
        "gemini_embed_model": "gemini-embedding-001",
        "nvidia_base_url": "https://integrate.api.nvidia.com/v1",
        "nvidia_llm_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia_embed_model": "nvidia/nemotron-3.5-embed-1b",
        "nvidia_disable_thinking": True,
        "embedding_backend": "provider",
        "fastembed_embed_model": "nomic-ai/nomic-embed-text-v1.5-Q",
        "fastembed_cache_path": "",
    }
    for name, value in expected.items():
        assert fields[name].default == value, name
    assert _settings(max_upload_mb=10).max_upload_bytes == 10 * 1024 * 1024


def test_database_url_scheme_is_normalized_for_hosted_postgres() -> None:
    assert (
        _settings(database_url="postgres://user:pw@db.example.com:5432/rag?sslmode=require").database_url
        == "postgresql+psycopg://user:pw@db.example.com:5432/rag?sslmode=require"
    )
    assert (
        _settings(database_url="postgresql://user:pw@db.example.com:5432/rag").database_url
        == "postgresql+psycopg://user:pw@db.example.com:5432/rag"
    )
    assert (
        _settings(database_url="postgresql+psycopg://rag:rag@localhost:5433/rag").database_url
        == "postgresql+psycopg://rag:rag@localhost:5433/rag"
    )


def test_cors_origin_list_splits_and_strips() -> None:
    settings = _settings(cors_origins="http://a.test, http://b.test ,,")
    assert settings.cors_origin_list == ["http://a.test", "http://b.test"]


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="greater than CHUNK_OVERLAP_TOKENS"):
        _settings(chunk_size_tokens=100, chunk_overlap_tokens=100)
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS must be >= 0"):
        _settings(chunk_overlap_tokens=-1)
    with pytest.raises(ValidationError, match="TOP_K"):
        _settings(top_k=0)


def test_embedding_dim_is_fixed_to_database_column() -> None:
    with pytest.raises(ValidationError, match="EMBEDDING_DIM must be 768"):
        _settings(embedding_dim=384)


@pytest.mark.parametrize(
    "key",
    ["change-me-to-a-long-random-string", "short", "x" * 23],
)
def test_production_requires_strong_admin_key(key: str) -> None:
    with pytest.raises(ValidationError, match="ADMIN_API_KEY"):
        _settings(app_env="production", admin_api_key=key)


def test_production_accepts_long_admin_key() -> None:
    settings = _settings(app_env="production", admin_api_key="z" * 32)
    assert settings.app_env == "production"
    assert settings.admin_api_key == "z" * 32


def test_json_formatter_emits_machine_readable_fields() -> None:
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request_completed",
        args=(),
        exc_info=None,
    )
    record.event = "request_completed"
    record.status_code = 200
    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["message"] == "request_completed"
    assert payload["event"] == "request_completed"
    assert payload["status_code"] == 200
    assert "ts" in payload


def test_json_formatter_includes_exception_trace() -> None:
    try:
        raise ValueError("bad thing")
    except ValueError:
        import sys

        exc_info = sys.exc_info()
    record = logging.LogRecord(
        "app.test", logging.ERROR, __file__, 1, "request_failed", (), exc_info
    )
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: bad thing" in payload["exception"]
