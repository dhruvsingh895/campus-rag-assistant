"""FastAPI application factory: middleware, error handling, lifecycle and routes."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from sqlalchemy.exc import SQLAlchemyError

from app.ai import AIProviderError, get_ai_provider
from app.answering import InvalidModelOutput
from app.config import get_settings
from app.db import init_db
from app.extraction import ExtractionError
from app.logging_config import configure_logging
from app.rate_limit import limiter
from app.reranker import RerankerError
from app.routers import documents, public
from app.security import UploadError

logger = logging.getLogger(__name__)
settings = get_settings()
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _safe_request_id(request: Request) -> str:
    """Accept a bounded, log/header-safe client request id; otherwise generate a new one."""
    candidate = request.headers.get("x-request-id", "").strip()
    if candidate and _REQUEST_ID_PATTERN.fullmatch(candidate):
        return candidate
    return uuid.uuid4().hex[:12]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(settings.log_level)
    init_db()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    logger.info(
        "startup_complete",
        extra={
            "event": "startup_complete",
            "app_env": settings.app_env,
            "provider": settings.ai_provider,
            "retrieval_mode": settings.retrieval_mode,
            "rerank_enabled": settings.rerank_enabled,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "top_k": settings.top_k,
        },
    )
    yield
    try:
        provider = get_ai_provider()
        if hasattr(provider, "close"):
            provider.close()  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - shutdown best effort
        pass


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


def create_app() -> FastAPI:
    configure_logging(settings.log_level)
    app = FastAPI(
        title="Campus RAG Assistant",
        description=(
            "A citation-first RAG assistant for university rules and syllabi. "
            "Answers only from uploaded documents and refuses when evidence is missing."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    limiter.enabled = settings.rate_limit_enabled

    trusted_hosts = settings.trusted_host_list
    if trusted_hosts != ["*"]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = _safe_request_id(request)
        request.state.request_id = request_id
        started = time.perf_counter()

        # Reject obviously oversized uploads before multipart parsing when Content-Length is present.
        if request.method == "POST" and request.url.path == "/api/documents":
            content_length = request.headers.get("content-length")
            if content_length and content_length.isdigit():
                if int(content_length) > settings.max_upload_bytes + 64 * 1024:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": f"File is too large. The maximum size is {settings.max_upload_mb} MB."
                        },
                        headers={"X-Request-ID": request_id},
                    )

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            logger.exception(
                "request_failed",
                extra={
                    "event": "request_failed",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": duration_ms,
                },
            )
            raise
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_completed",
            extra={
                "event": "request_completed",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    # Added last so CORS is outermost and also adds headers to early middleware responses (413).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.exception_handler(UploadError)
    async def _upload_error(request: Request, exc: UploadError) -> JSONResponse:
        return _error(exc.status_code, exc.detail)

    @app.exception_handler(ExtractionError)
    async def _extraction_error(request: Request, exc: ExtractionError) -> JSONResponse:
        return _error(exc.status_code, exc.detail)

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please slow down and try again shortly."},
            headers={"Retry-After": "60"},
        )

    @app.exception_handler(AIProviderError)
    async def _ai_unavailable(request: Request, exc: AIProviderError) -> JSONResponse:
        logger.error("ai_provider_error", extra={"event": "ai_provider_error", "error": str(exc)})
        return _error(503, "The AI service is temporarily unavailable. Please try again.")

    @app.exception_handler(RerankerError)
    async def _reranker_unavailable(request: Request, exc: RerankerError) -> JSONResponse:
        logger.error("reranker_error", extra={"event": "reranker_error", "error": str(exc)})
        return _error(503, "The reranker is temporarily unavailable. Please try again.")

    @app.exception_handler(InvalidModelOutput)
    async def _invalid_output(request: Request, exc: InvalidModelOutput) -> JSONResponse:
        logger.error("invalid_model_output", extra={"event": "invalid_model_output", "error": str(exc)})
        return _error(502, "The model returned an unreadable answer. Please try again.")

    @app.exception_handler(SQLAlchemyError)
    async def _database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("database_error", extra={"event": "database_error", "error": str(exc)})
        return _error(503, "The database is temporarily unavailable. Please try again.")

    app.include_router(public.router)
    app.include_router(documents.router)
    return app


app = create_app()
