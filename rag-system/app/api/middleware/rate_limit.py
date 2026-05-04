"""
Per-tenant rate limiting middleware (P2).

Not active unless ``settings.rate_limit.enabled = True``.
Uses Redis sliding window counters keyed by ``tenant_id``.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, TypeGuard

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.clients.redis import RateLimitResult
from app.core.config import Settings, get_settings
from app.core.exceptions import CacheError
from app.core.logging import get_logger
from app.core.security import decode_access_token, verify_service_key


logger = get_logger(__name__)

_EXCLUDED_PATHS = {
    "/api/v1/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/metrics",
}
_WINDOW_SECONDS = 60


class _RateLimitCache(Protocol):
    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int = _WINDOW_SECONDS,
    ) -> RateLimitResult: ...


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter keyed by tenant_id.

    Reads the tenant_id from service-key auth or JWT claims. Falls back to the
    client IP when no authenticated tenant can be resolved.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        settings = get_settings()

        if not settings.rate_limit.enabled or _is_excluded(request):
            return await call_next(request)

        cache = getattr(request.app.state, "redis_cache", None)
        if not _supports_rate_limit(cache):
            logger.warning("rate_limit_unavailable", path=request.url.path)
            return await call_next(request)

        limit = max(
            1,
            settings.rate_limit.requests_per_minute + max(settings.rate_limit.burst_size, 0),
        )
        identity = _resolve_identity(request, settings)
        key = _rate_limit_key(identity)

        try:
            result = await cache.check_rate_limit(key, limit, window_seconds=_WINDOW_SECONDS)
        except CacheError as exc:
            logger.warning("rate_limit_failed_open", path=request.url.path, error=str(exc))
            return await call_next(request)

        if not result.allowed:
            return _rate_limited_response(result)

        response = await call_next(request)
        _apply_rate_limit_headers(response, result)
        return response


def _is_excluded(request: Request) -> bool:
    if request.method == "OPTIONS":
        return True
    return request.url.path in _EXCLUDED_PATHS


def _supports_rate_limit(cache: object) -> TypeGuard[_RateLimitCache]:
    return hasattr(cache, "check_rate_limit")


def _resolve_identity(request: Request, settings: Settings) -> str:
    authorization = request.headers.get("Authorization", "")

    service_tenant = verify_service_key(authorization, settings)
    if service_tenant:
        return f"tenant:{service_tenant}"

    if authorization.startswith("Bearer "):
        token = authorization.removeprefix("Bearer ").strip()
        try:
            payload = decode_access_token(token, settings)
            tenant_id = str(payload.get("tenant_id", "")).strip()
            if tenant_id:
                return f"tenant:{tenant_id}"
        except Exception:
            logger.debug("rate_limit_jwt_decode_failed")

    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def _rate_limit_key(identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"rate_limit:{digest}"


def _rate_limited_response(result: RateLimitResult) -> JSONResponse:
    headers = _rate_limit_headers(result)
    headers["Retry-After"] = str(result.reset_after_seconds)
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded."},
        headers=headers,
    )


def _apply_rate_limit_headers(response: Response, result: RateLimitResult) -> None:
    for name, value in _rate_limit_headers(result).items():
        response.headers[name] = value


def _rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    return {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(max(result.remaining, 0)),
        "X-RateLimit-Reset": str(result.reset_after_seconds),
    }
