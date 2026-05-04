"""Docker-gated integration tests for real infrastructure dependencies."""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import select

from app.clients.redis import create_redis_cache
from app.core.config import RedisSettings, Settings
from app.models.api_schemas import QueryRequestSchema
from app.models.db_models import TenantORM
from app.models.enums import RetrievalMode
from app.services.pipeline import AgenticRAGWorkflow


pytestmark = pytest.mark.integration_real


async def test_postgres_container_persists_metadata(db_session) -> None:
    tenant = TenantORM(id="tenant-real", name="Real Tenant", is_active=True)
    db_session.add(tenant)
    await db_session.commit()

    result = await db_session.scalar(select(TenantORM).where(TenantORM.id == "tenant-real"))

    assert result is not None
    assert result.name == "Real Tenant"


async def test_redis_container_cache_round_trip(redis_container: str) -> None:
    cache = create_redis_cache(RedisSettings(url=redis_container))

    try:
        await cache.set("test:key", "value", ttl_seconds=30)
        assert await cache.get("test:key") == "value"
        await cache.delete("test:key")
        assert await cache.get("test:key") is None
    finally:
        await cache.close()


async def test_qdrant_container_responds(qdrant_container) -> None:
    collections = qdrant_container.get_collections()

    assert collections is not None


async def test_pipeline_uses_real_redis_cache_with_fake_services(
    redis_container: str,
    mock_embedding_service,
    mock_llm_service,
    sample_retrieved_chunk,
    fake_metadata_service,
    fake_retriever,
    fake_reranker,
) -> None:
    cache = create_redis_cache(RedisSettings(url=redis_container))
    fake_retriever.results = [sample_retrieved_chunk]
    pipeline = AgenticRAGWorkflow(
        embedding_service=mock_embedding_service,
        retrieval_service=fake_retriever,
        rerank_service=fake_reranker,
        llm_service=mock_llm_service,
        metadata_service=fake_metadata_service,
        cache=cache,
        settings=Settings(),
    )
    request = QueryRequestSchema(
        query="What is the safe temperature?",
        tenant_id="tenant-acme",
        top_k=1,
        retrieval_mode=RetrievalMode.HYBRID,
        filters={},
        stream=False,
    )

    try:
        first = await pipeline.query(request, user_id="user-1", tenant_id="tenant-acme")
        await asyncio.sleep(0.05)
        second = await pipeline.query(request, user_id="user-1", tenant_id="tenant-acme")
    finally:
        await cache.close()

    assert first.answer == second.answer
    assert mock_llm_service.generate_calls == 1
