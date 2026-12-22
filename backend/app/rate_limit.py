"""Per-IP rate limiting (slowapi, in-memory)."""

from __future__ import annotations

from fastapi import Request
from slowapi import Limiter

from app.config import get_settings

_settings = get_settings()


def client_ip(request: Request) -> str:
    """Use X-Forwarded-For only when explicitly behind a trusted proxy; rightmost hop is the client."""
    if _settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            return hops[-1]
    return request.client.host if request.client and request.client.host else "127.0.0.1"


# Memory storage means limits are per worker process: run a single worker (documented limitation).
limiter = Limiter(
    key_func=client_ip,
    headers_enabled=False,
    enabled=_settings.rate_limit_enabled,
    key_prefix="campus-rag",
)
