"""Integration tests for the ingestion endpoint with dependency overrides."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Request
import httpx
import pytest_asyncio

from app.core.exceptions import AuthError, DuplicateDocumentError, IngestionError
from app.dependencies import get_current_user, get_ingestion_service
from app.main import create_app
from app.models.api_schemas import IngestResponseSchema
from app.models.enums import DocumentStatus


@dataclass
class _FakeUser:
    id: str = "user-001"
    tenant_id: str = "tenant-acme"
    role: str = "admin"
    is_active: bool = True


class _FakeIngestionService:
    async def ingest(self, file_bytes, file_name, tenant_id, metadata, chunking_strategy):
        del tenant_id, metadata, chunking_strategy
        if not file_bytes:
            raise IngestionError("Cannot ingest an empty file")
        if file_name == "duplicate.txt":
            raise DuplicateDocumentError("Document already exists")
        return IngestResponseSchema(
            document_id="doc-ingest",
            status=DocumentStatus.INDEXED,
            chunk_count=1,
            message=f"Indexed {file_name}",
        )


@pytest_asyncio.fixture
async def ingestion_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    fake_user = _FakeUser()
    fake_ingestion = _FakeIngestionService()

    async def _override_current_user(request: Request):
        auth_header = request.headers.get("authorization")
        if auth_header != "Bearer test-token":
            raise AuthError("Invalid bearer token")
        return fake_user

    async def _override_ingestion_service():
        return fake_ingestion

    app.dependency_overrides[get_current_user] = _override_current_user
    app.dependency_overrides[get_ingestion_service] = _override_ingestion_service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    app.dependency_overrides = {}


async def test_ingest_text_file_returns_202(ingestion_client: httpx.AsyncClient) -> None:
    response = await ingestion_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer test-token"},
        data={
            "tenant_id": "tenant-acme",
            "document_type": "manual",
            "chunking_strategy": "fixed_token",
        },
        files={"file": ("manual.txt", b"Transformer safe temperature is 85C.", "text/plain")},
    )

    assert response.status_code == 202
    assert response.json()["status"] == DocumentStatus.INDEXED.value


async def test_ingest_duplicate_returns_409(ingestion_client: httpx.AsyncClient) -> None:
    response = await ingestion_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer test-token"},
        data={
            "tenant_id": "tenant-acme",
            "document_type": "manual",
            "chunking_strategy": "fixed_token",
        },
        files={"file": ("duplicate.txt", b"same content", "text/plain")},
    )

    assert response.status_code == 409


async def test_ingest_cross_tenant_returns_403(ingestion_client: httpx.AsyncClient) -> None:
    response = await ingestion_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer test-token"},
        data={
            "tenant_id": "tenant-other",
            "document_type": "manual",
            "chunking_strategy": "fixed_token",
        },
        files={"file": ("manual.txt", b"content", "text/plain")},
    )

    assert response.status_code == 403


async def test_ingest_empty_file_returns_400(ingestion_client: httpx.AsyncClient) -> None:
    response = await ingestion_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer test-token"},
        data={
            "tenant_id": "tenant-acme",
            "document_type": "manual",
            "chunking_strategy": "fixed_token",
        },
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400


async def test_ingest_without_token_returns_401(ingestion_client: httpx.AsyncClient) -> None:
    response = await ingestion_client.post(
        "/api/v1/ingest",
        data={
            "tenant_id": "tenant-acme",
            "document_type": "manual",
            "chunking_strategy": "fixed_token",
        },
        files={"file": ("manual.txt", b"content", "text/plain")},
    )

    assert response.status_code == 401
