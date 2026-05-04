"""Health-check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_cache, get_db_session, get_qdrant_client, get_settings
from app.interfaces.cache import BaseCache
from app.models.api_schemas import HealthResponseSchema


router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponseSchema)
async def health_check(
    qdrant=Depends(get_qdrant_client),
    db_session: AsyncSession = Depends(get_db_session),
    cache: BaseCache = Depends(get_cache),
    settings=Depends(get_settings),
) -> HealthResponseSchema:
    """Deep health check for infrastructure dependencies."""
    qdrant_ok = await _check_qdrant(qdrant, settings.qdrant.collection_name)
    postgres_ok = await _check_postgres(db_session)
    redis_ok = await _check_redis(cache)

    status = "healthy" if (qdrant_ok and postgres_ok and redis_ok) else "degraded"

    return HealthResponseSchema(
        status=status,
        dependencies={
            "qdrant": "ok" if qdrant_ok else "error",
            "postgres": "ok" if postgres_ok else "error",
            "redis": "ok" if redis_ok else "error",
        },
        version=settings.app_version,
        environment=settings.environment,
    )


async def _check_qdrant(qdrant, collection_name: str) -> bool:
    try:
        return await qdrant.collection_exists(collection_name)
    except Exception:
        return False


async def _check_postgres(session: AsyncSession) -> bool:
    try:
        await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def _check_redis(cache: BaseCache) -> bool:
    try:
        health_check = getattr(cache, "health_check", None)
        if callable(health_check):
            result = await health_check()
            return bool(result)
        return True
    except Exception:
        return False
