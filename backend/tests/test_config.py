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
        "max_context_tokens": 4000,
        "llm_max_tokens": 2048,
        "llm_num_ctx": 8192,
        "rate_limit_enabled": True,
        "rate_limit_ask": "10/minute",
        "rate_limit_feedback": "20/minute",
        "rate_limit_documents": "30/minute",
        "trust_proxy_headers": False,
        "trusted_hosts": "*",
        "max_upload_mb": 50,
        "max_pdf_pages": 500,
        "gemini_llm_model": "gemini-2.5-flash-lite",
        "gemini_embed_model": "gemini-embedding-001",
        "nvidia_base_url": "https://integrate.api.nvidia.com/v1",
        "nvidia_llm_model": "qwen/qwen4-35b-a3b",
        "nvidia_embed_model": "nvidia/nemotron-3.5-embed-1b",
        "nvidia_disable_thinking": True,
        "embedding_backend": "provider",
        "fastembed_embed_model": "nomic-ai/nomic-embed-text-v1.5-Q",
        "fastembed_cache_path": "",
    }
    for name, value in expected.items():
        assert fields[name].default == value, name
    assert _settings(max_upload_mb=50).max_upload_bytes == 50 * 1024 * 1024
    assert _settings(max_upload_mb=12).max_upload_bytes == 12 * 1024 * 1024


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


def test_trusted_host_list_splits_and_defaults_to_wildcard() -> None:
    assert _settings(trusted_hosts=" localhost, 127.0.0.1,backend ").trusted_host_list == [
        "localhost",
        "127.0.0.1",
        "backend",
    ]
    assert _settings(trusted_hosts=" , ").trusted_host_list == ["*"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chunk_size_tokens": 8193}, "CHUNK_SIZE_TOKENS"),
        ({"top_k": 101}, "TOP_K"),
        ({"hybrid_candidates": 0}, "HYBRID_CANDIDATES"),
        ({"hybrid_candidates": 1001}, "HYBRID_CANDIDATES"),
        ({"rerank_candidates": 0}, "RERANK_CANDIDATES"),
        ({"rrf_k": 0}, "RRF_K"),
        ({"max_context_tokens": 200001}, "MAX_CONTEXT_TOKENS"),
        ({"llm_max_tokens": 0}, "LLM_MAX_TOKENS"),
        ({"llm_max_tokens": 32769}, "LLM_MAX_TOKENS"),
        ({"llm_num_ctx": 2048 + 1300}, "LLM_NUM_CTX"),
        ({"llm_temperature": -0.1}, "LLM_TEMPERATURE"),
        ({"llm_temperature": 2.1}, "LLM_TEMPERATURE"),
        ({"llm_seed": -1}, "LLM_SEED"),
        ({"llm_timeout_seconds": 0}, "LLM_TIMEOUT_SECONDS"),
        ({"llm_timeout_seconds": 601}, "LLM_TIMEOUT_SECONDS"),
        ({"embed_timeout_seconds": 0}, "EMBED_TIMEOUT_SECONDS"),
        ({"max_upload_mb": 0}, "MAX_UPLOAD_MB"),
        ({"max_upload_mb": 201}, "MAX_UPLOAD_MB"),
        ({"max_pdf_pages": 0}, "MAX_PDF_PAGES"),
        ({"max_pdf_pages": 2001}, "MAX_PDF_PAGES"),
    ],
)
def test_settings_reject_out_of_range_values(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _settings(**overrides)


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="greater than CHUNK_OVERLAP_TOKENS"):
        _settings(chunk_size_tokens=100, chunk_overlap_tokens=100)
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS must be >= 0"):
        _settings(chunk_overlap_tokens=-1)
    with pytest.raises(ValidationError, match="TOP_K"):
        _settings(top_k=0)
    with pytest.raises(ValidationError, match="MAX_CONTEXT_TOKENS"):
        _settings(max_context_tokens=0)


def test_embedding_dim_is_fixed_to_database_column() -> None:
    with pytest.raises(ValidationError, match="EMBEDDING_DIM must be 768"):
        _settings(embedding_dim=384)


def test_production_env_loads() -> None:
    settings = _settings(app_env="production")
    assert settings.app_env == "production"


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
