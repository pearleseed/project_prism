"""Integration tests for query endpoints with dependency overrides."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Request
import httpx
import pytest_asyncio

from app.core.exceptions import AuthError, PermissionError, RetrievalError
from app.dependencies import get_current_user, get_ingestion_service, get_pipeline
from app.main import create_app
from app.models.api_schemas import IngestResponseSchema
from app.models.domain import RAGResponse, RetrievedChunk, TextChunk
from app.models.enums import DocumentStatus


@dataclass
class _FakeUser:
    id: str = "user-001"
    tenant_id: str = "tenant-acme"
    role: str = "admin"


class _FakeIngestionService:
    def __init__(self, store: dict[str, list[str]]) -> None:
        self._store = store
        self._counter = 0

    async def ingest(self, file_bytes, file_name, tenant_id, metadata, chunking_strategy):
        del metadata, chunking_strategy
        self._counter += 1
        text = file_bytes.decode("utf-8", errors="ignore")
        self._store.setdefault(tenant_id, []).append(text)
        return IngestResponseSchema(
            document_id=f"doc-{self._counter}",
            status=DocumentStatus.INDEXED,
            chunk_count=1,
            message=f"Indexed {file_name}",
        )


class _FakePipeline:
    def __init__(self, store: dict[str, list[str]]) -> None:
        self._store = store
        self.last_request = None

    async def query(self, request, user_id: str, tenant_id: str) -> RAGResponse:
        del user_id
        self.last_request = request
        if request.tenant_id != tenant_id:
            raise PermissionError("Cannot query across tenants")
        if "retrieval-error" in request.query:
            raise RetrievalError("Vector store failed")

        tenant_docs = self._store.get(tenant_id, [])
        joined = "\n".join(tenant_docs)

        if joined:
            answer = f"Answer based on context: {joined}"
            source = RetrievedChunk(
                chunk=TextChunk(
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    tenant_id=tenant_id,
                    content=joined,
                    token_count=max(1, len(joined.split())),
                    chunk_index=0,
                    metadata={"document_type": "manual"},
                ),
                dense_score=0.9,
                sparse_score=0.8,
                fusion_score=0.85,
                rerank_score=0.95,
            )
            sources = [source]
        else:
            answer = f"Answer based on context: {request.query}"
            sources = []

        return RAGResponse(
            query_id="q-test",
            answer=answer,
            sources=sources,
            latency_breakdown={
                "embedding_ms": 1.0,
                "retrieval_ms": 1.0,
                "rerank_ms": 1.0,
                "llm_ms": 1.0,
            },
            total_latency_ms=4.0,
            model_used="gpt-4o-mini",
            tokens_used=32,
        )

    async def query_stream(self, request, user_id: str, tenant_id: str):
        del request, user_id, tenant_id
        yield 'data: {"token":"Answer based on context"}\n\n'
        yield 'data: {"event":"done","query_id":"q-stream","sources":[],"total_latency_ms":1.0}\n\n'


@pytest_asyncio.fixture
async def api_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    store: dict[str, list[str]] = {}
    fake_user = _FakeUser()
    fake_pipeline = _FakePipeline(store)
    fake_ingestion = _FakeIngestionService(store)

    async def _override_current_user(request: Request):
        auth_header = request.headers.get("authorization")
        if auth_header is None:
            raise AuthError("Missing bearer token")
        if auth_header != "Bearer test-token":
            raise AuthError("Invalid bearer token")
        return fake_user

    async def _override_pipeline():
        return fake_pipeline

    async def _override_ingestion_service():
        return fake_ingestion

    app.dependency_overrides[get_current_user] = _override_current_user
    app.dependency_overrides[get_pipeline] = _override_pipeline
    app.dependency_overrides[get_ingestion_service] = _override_ingestion_service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    app.dependency_overrides = {}


async def test_query_returns_200_with_valid_token(api_client: httpx.AsyncClient) -> None:
    """Authenticated query returns 200."""
    response = await api_client.post(
        "/api/v1/query",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "What is the answer?",
            "tenant_id": "tenant-acme",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "answer" in payload


async def test_query_returns_401_without_token(api_client: httpx.AsyncClient) -> None:
    """Unauthenticated request returns 401."""
    response = await api_client.post(
        "/api/v1/query",
        json={
            "query": "What is the answer?",
            "tenant_id": "tenant-acme",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert response.status_code == 401


async def test_query_returns_403_for_cross_tenant_request(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post(
        "/api/v1/query",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "What is the answer?",
            "tenant_id": "tenant-other",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert response.status_code == 403


async def test_query_returns_422_for_invalid_top_k(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post(
        "/api/v1/query",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "What is the answer?",
            "tenant_id": "tenant-acme",
            "top_k": 0,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert response.status_code == 422


async def test_query_maps_retrieval_errors_to_502(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post(
        "/api/v1/query",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "retrieval-error",
            "tenant_id": "tenant-acme",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert response.status_code == 502
    assert response.json()["error"] == "RetrievalError"


async def test_query_stream_returns_sse(api_client: httpx.AsyncClient) -> None:
    """Streaming endpoint returns text/event-stream content type."""
    response = await api_client.post(
        "/api/v1/query/stream",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "Stream this",
            "tenant_id": "tenant-acme",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("\n\n")


async def test_ingest_then_query_retrieves_content(api_client: httpx.AsyncClient) -> None:
    """Document ingested and then queried returns relevant answer."""
    ingest_response = await api_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer test-token"},
        data={
            "tenant_id": "tenant-acme",
            "document_type": "manual",
            "chunking_strategy": "docling_native",
        },
        files={
            "file": (
                "manual.txt",
                b"Transformer maximum safe temperature is 85C.",
                "text/plain",
            )
        },
    )

    assert ingest_response.status_code == 202

    query_response = await api_client.post(
        "/api/v1/query",
        headers={"Authorization": "Bearer test-token"},
        json={
            "query": "What is the maximum safe temperature?",
            "tenant_id": "tenant-acme",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "filters": {},
            "stream": False,
        },
    )

    assert query_response.status_code == 200
    answer = query_response.json()["answer"].lower()
    assert "85" in answer
