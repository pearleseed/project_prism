from __future__ import annotations

from collections.abc import Iterator

from fastapi import FastAPI
import httpx
import pytest

from app.api.middleware.rate_limit import RateLimitMiddleware
from app.clients.redis import RateLimitResult
from app.core.config import get_settings


class FakeRateLimitCache:
    def __init__(self, results: list[RateLimitResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, int, int]] = []

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        self.calls.append((key, limit, window_seconds))
        return self.results.pop(0)


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _build_app(cache: FakeRateLimitCache | None) -> FastAPI:
    app = FastAPI()
    if cache is not None:
        app.state.redis_cache = cache
    app.add_middleware(RateLimitMiddleware)

    @app.get("/private")
    async def private() -> dict[str, bool]:
        return {"ok": True}

    return app


async def test_rate_limit_is_skipped_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RATE_LIMIT__ENABLED", "false")
    cache = FakeRateLimitCache([])
    app = _build_app(cache)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/private")

    assert response.status_code == 200
    assert cache.calls == []


async def test_rate_limit_allows_requests_and_adds_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT__ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT__REQUESTS_PER_MINUTE", "5")
    monkeypatch.setenv("RATE_LIMIT__BURST_SIZE", "2")
    cache = FakeRateLimitCache([RateLimitResult(True, 7, 6, 60)])
    app = _build_app(cache)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/private")

    assert response.status_code == 200
    assert cache.calls[0][1:] == (7, 60)
    assert response.headers["X-RateLimit-Limit"] == "7"
    assert response.headers["X-RateLimit-Remaining"] == "6"
    assert response.headers["X-RateLimit-Reset"] == "60"


async def test_rate_limit_rejects_when_limit_is_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT__ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT__REQUESTS_PER_MINUTE", "1")
    monkeypatch.setenv("RATE_LIMIT__BURST_SIZE", "0")
    cache = FakeRateLimitCache([RateLimitResult(False, 1, 0, 42)])
    app = _build_app(cache)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/private")

    assert response.status_code == 429
    assert response.json() == {"detail": "Rate limit exceeded."}
    assert response.headers["Retry-After"] == "42"
    assert response.headers["X-RateLimit-Limit"] == "1"
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert response.headers["X-RateLimit-Reset"] == "42"
