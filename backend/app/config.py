"""Application settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunables live here so stages/evaluation can override any value per run."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Campus RAG Assistant"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5433/rag"

    # Admin
    admin_api_key: str = "change-me-to-a-long-random-string"

    # AI provider
    ai_provider: Literal["ollama", "gemini", "nvidia"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen3:4b"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_disable_thinking: bool = True
    gemini_api_key: str = ""
    gemini_llm_model: str = "gemini-2.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_llm_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nvidia_disable_thinking: bool = True
    # Embeddings can use the provider's API (default) or a local CPU FastEmbed model. The local
    # option keeps the chat provider while avoiding hosted embedding outages/rate limits.
    embedding_backend: Literal["provider", "fastembed"] = "provider"
    fastembed_embed_model: str = "nomic-ai/nomic-embed-text-v1.5-Q"
    # Empty = FastEmbed default cache (FASTEMBED_CACHE_PATH env or temp dir).
    fastembed_cache_path: str = ""
    embedding_dim: int = 768

    # Retrieval / generation
    # 300/40 was selected on the dev evaluation split (see docs/EVALUATION.md).
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 40
    top_k: int = 5
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    hybrid_candidates: int = 20
    rrf_k: int = 60
    rerank_enabled: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 15

    llm_max_tokens: int = 512
    llm_temperature: float = 0.0
    llm_seed: int = 42
    llm_num_ctx: int = 6144
    llm_timeout_seconds: float = 120.0
    embed_timeout_seconds: float = 60.0

    # Uploads
    upload_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 10
    max_pdf_pages: int = 200

    # Rate limits (slowapi limit strings, per client IP)
    rate_limit_enabled: bool = True
    # Only enable behind a trusted reverse proxy (e.g. Render) that sets X-Forwarded-For.
    trust_proxy_headers: bool = False
    rate_limit_ask: str = "10/minute"
    rate_limit_feedback: str = "20/minute"
    rate_limit_admin: str = "30/minute"

    # CORS
    cors_origins: str = "http://localhost:5173,http://localhost:8080"

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: object) -> object:
        """Accept hosted Postgres URLs (Render/Neon often use postgres:// or postgresql://)."""
        if isinstance(value, str):
            for prefix in ("postgres://", "postgresql://"):
                if value.startswith(prefix):
                    return "postgresql+psycopg://" + value[len(prefix) :]
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @model_validator(mode="after")
    def _validate_consistency(self) -> Settings:
        if self.chunk_overlap_tokens < 0:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be >= 0")
        if self.chunk_size_tokens <= self.chunk_overlap_tokens:
            raise ValueError("CHUNK_SIZE_TOKENS must be greater than CHUNK_OVERLAP_TOKENS")
        if self.top_k < 1:
            raise ValueError("TOP_K must be >= 1")
        if self.embedding_dim != 768:
            raise ValueError("EMBEDDING_DIM must be 768 (the database column is vector(768))")
        if self.app_env == "production":
            if self.admin_api_key == "change-me-to-a-long-random-string" or len(self.admin_api_key) < 24:
                raise ValueError("Set a strong ADMIN_API_KEY (>= 24 chars) in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
