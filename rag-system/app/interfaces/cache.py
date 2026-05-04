"""
Abstract BaseCache contract.

Provides a minimal key-value TTL cache interface. The concrete Redis
implementation (``app/clients/redis.py``) implements this. ``CacheError``
is intentionally non-fatal — services should catch it, log it, and continue
without caching rather than propagating it to the user.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseCache(ABC):
    """Contract for async key-value caching with TTL support.

    Used for:
    - Query result cache: SHA-256(query + filters) → serialized RAGResponse
    - Embedding cache: SHA-256(text) → serialized dense vector
    """

    @abstractmethod
    async def get(self, key: str) -> str | None:
        """Retrieve a cached value by key.

        Args:
            key: Cache key (typically a content hash).

        Returns:
            The cached string value, or ``None`` if the key is absent or expired.

        Raises:
            CacheError: On connection failure (implementations should wrap
                        redis exceptions in this).
        """
        ...

    @abstractmethod
    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        """Store a value with a time-to-live.

        Args:
            key: Cache key.
            value: String value to store (callers are responsible for
                   serialising complex objects to JSON before calling this).
            ttl_seconds: Expiry in seconds. Defaults to 300 (5 min).

        Raises:
            CacheError: On connection failure.
        """
        ...

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Invalidate a cached entry.

        Args:
            key: Cache key to remove. No-op if the key does not exist.

        Raises:
            CacheError: On connection failure.
        """
        ...
