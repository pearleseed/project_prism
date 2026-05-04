"""Shared test fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


PostgresContainer: Any = None
QdrantContainer: Any = None
RedisContainer: Any = None

try:
    from testcontainers.postgres import PostgresContainer as _PostgresContainer
    from testcontainers.qdrant import QdrantContainer as _QdrantContainer
    from testcontainers.redis import RedisContainer as _RedisContainer

    PostgresContainer = _PostgresContainer
    QdrantContainer = _QdrantContainer
    RedisContainer = _RedisContainer
except ImportError:  # pragma: no cover - optional local dependency
    pass

# Ensure the project root (containing the `app` package) is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers used by the test pyramid."""
    config.addinivalue_line(
        "markers",
        "integration_real: requires Docker-backed Postgres, Qdrant, or Redis",
    )


class InMemoryCache:
    """Deterministic async cache used by unit tests."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.set_calls = 0

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        del ttl_seconds
        self.set_calls += 1
        self.store[key] = value

    async def delete(self, key: str) -> None:
        self.store.pop(key, None)

    async def close(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True


class FakeEmbeddingService:
    """Stub embedder: stable dense vectors and sparse maps, no model downloads."""

    dense_dimension = 1024

    def __init__(self) -> None:
        self.dense_calls: list[list[str]] = []
        self.sparse_calls: list[list[str]] = []

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_calls.append(list(texts))
        return [self._vector_for(text) for text in texts]

    async def embed_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        self.sparse_calls.append(list(texts))
        return [self._sparse_for(text) for text in texts]

    async def embed_query(self, text: str) -> tuple[list[float], dict[int, float]]:
        dense = (await self.embed_dense([text]))[0]
        sparse = (await self.embed_sparse([text]))[0]
        return dense, sparse

    async def close(self) -> None:
        return None

    @classmethod
    def _vector_for(cls, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [digest[i % len(digest)] / 255 for i in range(cls.dense_dimension)]

    @staticmethod
    def _sparse_for(text: str) -> dict[int, float]:
        words = text.lower().split() or ["empty"]
        return {
            int(hashlib.sha256(word.encode()).hexdigest(), 16) % 30_000: 1.0 for word in words[:10]
        }


class FakeLLMService:
    """Stub LLM that echoes the query in a predictable response."""

    def __init__(self) -> None:
        self.generate_calls = 0
        self.stream_calls = 0
        self.prompts: list[str] = []

    async def generate(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        del system_prompt, context, max_tokens, temperature
        self.generate_calls += 1
        self.prompts.append(query)
        return f"Answer based on context: {query}"

    async def generate_stream(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
    ):
        del system_prompt, context, max_tokens
        self.stream_calls += 1
        yield "Answer based on context: "
        yield query

    async def close(self) -> None:
        return None


class FakeMetadataService:
    """Metadata service stub with tenant, document, and conversation behavior."""

    def __init__(self, *, existing_tenant: str = "tenant-acme") -> None:
        self.existing_tenant = existing_tenant
        self.documents_by_hash: dict[tuple[str, str], Any] = {}
        self.created_documents: list[Any] = []
        self.status_updates: list[tuple[str, Any, int | None]] = []
        self.logged_queries = 0
        self.turns: list[Any] = []
        self.users: dict[tuple[str, str], Any] = {}

    async def verify_tenant(self, tenant_id: str) -> bool:
        return tenant_id == self.existing_tenant

    async def get_document_by_hash(self, tenant_id: str, file_hash: str) -> Any | None:
        return self.documents_by_hash.get((tenant_id, file_hash))

    async def create_document(
        self, tenant_id: str, file_name: str, file_hash: str, metadata: dict
    ) -> Any:
        document = SimpleNamespace(
            id=f"doc-{len(self.created_documents) + 1}",
            tenant_id=tenant_id,
            file_name=file_name,
            file_hash=file_hash,
            metadata_=metadata,
        )
        self.created_documents.append(document)
        self.documents_by_hash[(tenant_id, file_hash)] = document
        return document

    async def update_document_status(
        self, document_id: str, status: Any, chunk_count: int | None = None
    ) -> None:
        self.status_updates.append((document_id, status, chunk_count))

    async def log_query(self, query_request: Any, response: Any) -> None:
        del query_request, response
        self.logged_queries += 1

    async def get_recent_conversation_turns(
        self, conversation_id: str, tenant_id: str, user_id: str, limit: int = 10
    ) -> list[Any]:
        del conversation_id, tenant_id, user_id, limit
        return list(self.turns)

    async def append_conversation_turns(self, **kwargs: Any) -> None:
        self.turns.append(SimpleNamespace(role="user", content=kwargs["user_message"]))
        self.turns.append(SimpleNamespace(role="assistant", content=kwargs["assistant_message"]))

    async def get_user_by_id(self, user_id: str, tenant_id: str) -> Any | None:
        return self.users.get((user_id, tenant_id))


class FakeRetriever:
    def __init__(self, results: list[Any] | None = None) -> None:
        self.results = results or []
        self.calls: list[Any] = []
        self.upserted_chunks: list[Any] = []

    async def search(
        self,
        query_request: Any,
        dense_vector: list[float],
        sparse_vector: dict[int, float],
    ):
        self.calls.append((query_request, dense_vector, sparse_vector))
        return list(self.results)

    async def upsert_chunks(self, chunks: list[Any]) -> None:
        self.upserted_chunks.extend(chunks)

    async def health_check(self) -> bool:
        return True


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Any], int]] = []

    async def rerank(self, query: str, candidates: list[Any], top_k: int) -> list[Any]:
        from dataclasses import replace

        self.calls.append((query, list(candidates), top_k))
        return [
            replace(candidate, rerank_score=1.0 - (idx * 0.1))
            for idx, candidate in enumerate(candidates[:top_k])
        ]


@pytest.fixture(scope="session")
def docker_available() -> bool:
    """Return True when a local Docker daemon is available for testcontainers."""
    if shutil.which("docker") is None:
        return False

    result = subprocess.run(
        ["docker", "info"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


@pytest_asyncio.fixture(scope="session")
async def postgres_container(docker_available: bool) -> AsyncIterator[str]:
    """Start a disposable Postgres container and return an asyncpg DSN."""
    if PostgresContainer is None:
        pytest.skip("testcontainers is not installed")

    if not docker_available:
        pytest.skip("Docker is unavailable; skipping testcontainers fixtures")

    with PostgresContainer("postgres:16-alpine") as container:
        dsn = container.get_connection_url().replace("+psycopg2", "+asyncpg")
        yield dsn


@pytest_asyncio.fixture(scope="session")
async def qdrant_container(docker_available: bool) -> AsyncIterator[Any]:
    """Start a disposable Qdrant container and return a connected client."""
    if QdrantContainer is None:
        pytest.skip("testcontainers is not installed")

    if not docker_available:
        pytest.skip("Docker is unavailable; skipping testcontainers fixtures")

    with QdrantContainer("qdrant/qdrant:v1.16.2") as container:
        yield container.get_client()


@pytest_asyncio.fixture(scope="session")
async def redis_container(docker_available: bool) -> AsyncIterator[str]:
    """Start a disposable Redis container and return a redis:// URL."""
    if RedisContainer is None:
        pytest.skip("testcontainers is not installed")

    if not docker_available:
        pytest.skip("Docker is unavailable; skipping testcontainers fixtures")

    with RedisContainer("redis:7-alpine") as container:
        host = container.get_container_host_ip()
        port = int(container.get_exposed_port(6379))
        yield f"redis://{host}:{port}/0"


@pytest_asyncio.fixture
async def db_session(postgres_container: str) -> AsyncIterator[Any]:
    """Create all ORM tables in a temporary Postgres DB and yield an async session."""
    from app.models.db_models import Base

    engine = create_async_engine(postgres_container, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def sample_text_chunk():
    """A minimal TextChunk for unit tests."""
    from app.models.domain import TextChunk

    return TextChunk(
        chunk_id="chunk-001",
        document_id="doc-001",
        tenant_id="tenant-acme",
        content="Transformers should not exceed 85°C operating temperature.",
        token_count=12,
        chunk_index=0,
        metadata={"page": 12, "section": "Safety Guidelines"},
        dense_vector=[0.1] * 1024,
        sparse_vector={101: 0.8, 202: 0.6, 303: 0.4},
    )


@pytest.fixture
def sample_retrieved_chunk(sample_text_chunk):
    from app.models.domain import RetrievedChunk

    return RetrievedChunk(
        chunk=sample_text_chunk,
        dense_score=0.8,
        sparse_score=0.7,
        fusion_score=0.75,
        rerank_score=0.95,
    )


@pytest.fixture
def sample_query_request():
    """A minimal QueryRequest for unit tests."""
    from app.models.domain import QueryRequest
    from app.models.enums import RetrievalMode

    return QueryRequest(
        query_id="qr-001",
        tenant_id="tenant-acme",
        user_id="user-001",
        raw_query="What are the risks of transformer overheating?",
        retrieval_mode=RetrievalMode.HYBRID,
        top_k_retrieval=200,
        top_k_rerank=7,
        score_threshold=0.3,
    )


@pytest.fixture
def mock_embedding_service():
    return FakeEmbeddingService()


@pytest.fixture
def mock_llm_service():
    return FakeLLMService()


@pytest.fixture
def in_memory_cache() -> InMemoryCache:
    return InMemoryCache()


@pytest.fixture
def fake_metadata_service() -> FakeMetadataService:
    return FakeMetadataService()


@pytest.fixture
def fake_retriever() -> FakeRetriever:
    return FakeRetriever()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def fake_user() -> Any:
    return SimpleNamespace(
        id="user-001",
        tenant_id="tenant-acme",
        role="admin",
        hashed_password="not-used",
        email="user@example.com",
        is_active=True,
    )


@pytest.fixture(autouse=True)
def _set_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure required settings variables exist during tests."""
    monkeypatch.setenv(
        "POSTGRES__DSN", os.getenv("POSTGRES__DSN", "postgresql+asyncpg://u:p@localhost:5432/db")
    )
    monkeypatch.setenv("LLM__API_KEY", os.getenv("LLM__API_KEY", "test-key"))
    monkeypatch.setenv("JWT__SECRET_KEY", os.getenv("JWT__SECRET_KEY", "test-secret-key"))
