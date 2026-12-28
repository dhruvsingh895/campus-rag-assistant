"""Per-IP rate limiting (slowapi, in-memory)."""

from __future__ import annotations

from ipaddress import ip_address

from fastapi import Request
from slowapi import Limiter

from app.config import get_settings

_settings = get_settings()


def _valid_ip(raw: str | None) -> str | None:
    """Return a canonical IPv4/IPv6 string when raw is a valid address, else None."""
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate or len(candidate) > 64:
        return None
    try:
        return str(ip_address(candidate))
    except ValueError:
        return None


def _socket_host(request: Request) -> str:
    host = request.client.host if request.client and request.client.host else "127.0.0.1"
    return _valid_ip(host) or host[:64]


def client_ip(request: Request) -> str:
    """Resolve the rate-limit key, trusting proxy headers only when explicitly enabled.

    ``CF-Connecting-IP`` (set by Cloudflare) is preferred when valid. Otherwise the rightmost
    valid ``X-Forwarded-For`` hop (the address appended by the trusted proxy) is used. Invalid
    values are ignored so arbitrary client-supplied strings cannot become limiter keys.
    """
    if _settings.trust_proxy_headers:
        cf_ip = _valid_ip(request.headers.get("cf-connecting-ip"))
        if cf_ip:
            return cf_ip
        forwarded = request.headers.get("x-forwarded-for", "")
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            rightmost = _valid_ip(hops[-1])
            if rightmost:
                return rightmost
    return _socket_host(request)


# Memory storage means limits are per worker process: run a single worker (documented limitation).
limiter = Limiter(
    key_func=client_ip,
    headers_enabled=False,
    enabled=_settings.rate_limit_enabled,
    key_prefix="campus-rag",
)
