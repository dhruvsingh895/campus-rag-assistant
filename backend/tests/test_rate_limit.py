"""Rate-limit client-IP resolution and proxy-header handling tests."""

from __future__ import annotations

from starlette.requests import Request

from app import rate_limit
from app.config import get_settings
from app.rate_limit import limiter


def _request(headers: dict[str, str] | None = None, client_host: str | None = "127.0.0.1") -> Request:
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope = {"type": "http", "method": "GET", "path": "/", "headers": raw_headers}
    if client_host is not None:
        scope["client"] = (client_host, 50000)
    return Request(scope)


def _set_trust(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        rate_limit,
        "_settings",
        get_settings().model_copy(update={"trust_proxy_headers": enabled}),
    )


def test_untrusted_proxy_headers_are_ignored(monkeypatch) -> None:
    _set_trust(monkeypatch, False)
    request = _request(
        {
            "X-Forwarded-For": "203.0.113.9",
            "CF-Connecting-IP": "198.51.100.7",
        },
        client_host="192.0.2.44",
    )
    assert rate_limit.client_ip(request) == "192.0.2.44"


def test_trusted_proxy_uses_rightmost_valid_forwarded_hop(monkeypatch) -> None:
    _set_trust(monkeypatch, True)
    # A client can spoof the left side; the trusted proxy appends the real address on the right.
    request = _request({"X-Forwarded-For": "203.0.113.99, 198.51.100.7"})
    assert rate_limit.client_ip(request) == "198.51.100.7"


def test_trusted_proxy_prefers_cloudflare_header_and_normalizes_ipv6(monkeypatch) -> None:
    _set_trust(monkeypatch, True)
    request = _request({"CF-Connecting-IP": " 2001:0db8::1 "})
    assert rate_limit.client_ip(request) == "2001:db8::1"

    # Cloudflare sets CF-Connecting-IP authoritatively; a spoofed X-Forwarded-For chain is ignored.
    request = _request(
        {
            "X-Forwarded-For": "203.0.113.99, 198.51.100.7",
            "CF-Connecting-IP": " 2001:0db8::1 ",
        }
    )
    assert rate_limit.client_ip(request) == "2001:db8::1"


def test_trusted_proxy_falls_back_to_rightmost_forwarded_hop_when_cloudflare_invalid(
    monkeypatch,
) -> None:
    _set_trust(monkeypatch, True)
    request = _request(
        {
            "X-Forwarded-For": "203.0.113.99, 198.51.100.7",
            "CF-Connecting-IP": "not-an-ip",
        }
    )
    assert rate_limit.client_ip(request) == "198.51.100.7"


def test_trusted_proxy_ignores_invalid_headers_and_falls_back_to_socket(monkeypatch) -> None:
    _set_trust(monkeypatch, True)
    for headers in (
        {"X-Forwarded-For": "not-an-ip"},
        {"X-Forwarded-For": "198.51.100.7, bad", "CF-Connecting-IP": "also bad"},
        {"CF-Connecting-IP": "x" * 200},
    ):
        request = _request(headers, client_host="192.0.2.10")
        assert rate_limit.client_ip(request) == "192.0.2.10"


def test_missing_socket_host_uses_loopback(monkeypatch) -> None:
    _set_trust(monkeypatch, True)
    assert rate_limit.client_ip(_request(client_host=None)) == "127.0.0.1"


def test_cloudflare_and_forwarded_client_ips_get_separate_rate_limit_buckets(
    client, monkeypatch
) -> None:
    _set_trust(monkeypatch, True)
    limiter.reset()
    limiter.enabled = True
    try:
        payload = {"question": "What is the attendance requirement?"}
        first_ip = {"CF-Connecting-IP": "203.0.113.10"}
        second_ip = {"CF-Connecting-IP": "198.51.100.20"}
        statuses = [
            client.post("/api/ask", json=payload, headers=first_ip).status_code for _ in range(11)
        ]
        assert statuses[:10] == [200] * 10
        assert statuses[10] == 429
        # A different visitor must not share the exhausted bucket.
        assert client.post("/api/ask", json=payload, headers=second_ip).status_code == 200
    finally:
        limiter.enabled = False
        limiter.reset()
