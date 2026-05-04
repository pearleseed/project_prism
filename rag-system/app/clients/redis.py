"""
Redis async client wrapper.

Wraps ``redis.asyncio`` for:
  - Query result caching (SHA-256 keyed)
  - Embedding caching
  - Rate limit counters (sliding window)
  - Connection pool management

Implements ``BaseCache``.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
import inspect
import time
from typing import cast
from uuid import uuid4

import redis.asyncio as aioredis
from redis.exceptions import RedisError
import structlog

from app.core.config import RedisSettings
from app.core.exceptions import CacheError
from app.interfaces.cache import BaseCache


log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int


class RedisCache(BaseCache):
    """Redis-backed async cache. Implements BaseCache.

    Uses a connection pool for efficient connection reuse.
    All ``RedisError`` exceptions are caught and re-raised as ``CacheError``
    so callers can treat cache failures as non-fatal.
    """

    def __init__(self, client: aioredis.Redis) -> None:
        """Initialise with a pre-built async Redis client.

        Prefer using ``create_redis_cache()`` which builds the client from
        ``RedisSettings``.
        """
        self._client = client

    # ------------------------------------------------------------------
    # BaseCache implementation
    # ------------------------------------------------------------------

    async def get(self, key: str) -> str | None:
        """Retrieve a cached value by key.

        Returns:
            The cached string value, or ``None`` if absent or expired.

        Raises:
            CacheError: On Redis connectivity or serialisation failure.
        """
        try:
            value = await self._client.get(key)
            if value is None:
                return None
            # redis.asyncio returns bytes; decode to str
            return value.decode("utf-8") if isinstance(value, bytes) else value
        except RedisError as exc:
            log.warning("redis_get_error", key=key, error=str(exc))
            raise CacheError(f"Redis GET failed for key '{key}': {exc}") from exc

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        """Store a value with a time-to-live.

        Raises:
            CacheError: On Redis connectivity failure.
        """
        try:
            await self._client.set(key, value, ex=ttl_seconds)
        except RedisError as exc:
            log.warning("redis_set_error", key=key, error=str(exc))
            raise CacheError(f"Redis SET failed for key '{key}': {exc}") from exc

    async def delete(self, key: str) -> None:
        """Invalidate a cached entry. No-op if key does not exist.

        Raises:
            CacheError: On Redis connectivity failure.
        """
        try:
            await self._client.delete(key)
        except RedisError as exc:
            log.warning("redis_delete_error", key=key, error=str(exc))
            raise CacheError(f"Redis DELETE failed for key '{key}': {exc}") from exc

    async def close(self) -> None:
        """Close the underlying connection pool gracefully."""
        await self._client.aclose()

    async def health_check(self) -> bool:
        """Ping Redis. Returns True if reachable."""
        try:
            ping_result = self._client.ping()
            if inspect.isawaitable(ping_result):
                return await ping_result
            return bool(ping_result)
        except RedisError:
            return False

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        """Atomically enforce a sliding-window request limit.

        The sorted set stores one member per accepted request. Denied requests
        are not inserted, so a busy client cannot extend its own lockout window.
        """
        now_ms = int(time.time() * 1000)
        window_ms = window_seconds * 1000
        ttl_seconds = max(window_seconds * 2, 1)
        member = f"{now_ms}:{uuid4().hex}"

        script = """
        local key = KEYS[1]
        local now_ms = tonumber(ARGV[1])
        local window_ms = tonumber(ARGV[2])
        local limit = tonumber(ARGV[3])
        local member = ARGV[4]
        local ttl_seconds = tonumber(ARGV[5])
        local window_start = now_ms - window_ms

        redis.call("ZREMRANGEBYSCORE", key, "-inf", window_start)
        local count = redis.call("ZCARD", key)

        if count >= limit then
            local oldest = redis.call("ZRANGE", key, 0, 0, "WITHSCORES")
            local reset_after_seconds = math.ceil(window_ms / 1000)
            if oldest[2] ~= nil then
                reset_after_seconds = math.max(
                    1,
                    math.ceil((tonumber(oldest[2]) + window_ms - now_ms) / 1000)
                )
            end
            return {0, limit, 0, reset_after_seconds}
        end

        redis.call("ZADD", key, now_ms, member)
        redis.call("EXPIRE", key, ttl_seconds)

        local remaining = limit - count - 1
        return {1, limit, remaining, math.ceil(window_ms / 1000)}
        """

        try:
            raw_result = await cast(
                Awaitable[object],
                self._client.eval(
                    script,
                    1,
                    key,
                    now_ms,
                    window_ms,
                    limit,
                    member,
                    ttl_seconds,
                ),
            )
        except RedisError as exc:
            log.warning("redis_rate_limit_error", key=key, error=str(exc))
            raise CacheError(f"Redis rate-limit check failed for key '{key}': {exc}") from exc

        if not isinstance(raw_result, list | tuple) or len(raw_result) != 4:
            raise CacheError(f"Unexpected Redis rate-limit response for key '{key}'")

        allowed_raw, limit_raw, remaining_raw, reset_raw = tuple(raw_result)
        return RateLimitResult(
            allowed=bool(_redis_int(allowed_raw)),
            limit=_redis_int(limit_raw),
            remaining=_redis_int(remaining_raw),
            reset_after_seconds=_redis_int(reset_raw),
        )


def _redis_int(value: object) -> int:
    """Convert integer-like Redis script results into Python ints."""
    if isinstance(value, int):
        return value
    if isinstance(value, str | bytes | bytearray):
        return int(value)
    raise CacheError(f"Unexpected Redis integer value: {value!r}")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_redis_cache(settings: RedisSettings) -> RedisCache:
    """Build a ``RedisCache`` from ``RedisSettings``.

    Creates a connection pool with the configured ``max_connections``.
    Call ``await cache.close()`` on application shutdown.

    Args:
        settings: The ``RedisSettings`` section from the root ``Settings``.

    Returns:
        A ready-to-use ``RedisCache`` instance.
    """
    pool = aioredis.ConnectionPool.from_url(
        settings.url,
        max_connections=settings.max_connections,
        decode_responses=False,  # We decode manually to control encoding
    )
    client: aioredis.Redis = aioredis.Redis(connection_pool=pool)
    log.info("redis_pool_created", url=settings.url, max_connections=settings.max_connections)
    return RedisCache(client)


# --- Extension Points ---
# 1. Replace Redis with Valkey / Dragonfly: swap the URL in ``RedisSettings`` —
#    both are wire-compatible with redis.asyncio.
# 2. Add cluster mode: use ``aioredis.RedisCluster.from_url(...)`` instead of
#    ``ConnectionPool.from_url``.
# 3. Add in-process fallback (e.g., ``cachetools.TTLCache``): implement a second
#    ``InMemoryCache(BaseCache)`` and compose them in a ``TieredCache`` wrapper
#    that checks the in-process cache first.
# 4. Add Prometheus metrics for cache hit/miss rate by injecting a ``Counter``
#    into ``get()`` and ``set()``.
