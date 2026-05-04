"""Integration tests for OpenAI-compatible adapter endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio


pytest.importorskip("structlog")

from app.core.config import get_settings as get_core_settings
from app.core.security import create_access_token
from app.dependencies import get_pipeline, get_settings as get_dependency_settings
from app.main import create_app
from app.models.domain import RAGResponse, RetrievedChunk, TextChunk
from app.models.enums import UserRole


class _FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, str, str]] = []

    async def query(
        self,
        request,
        user_id: str,
        tenant_id: str,
        conversation_id: str | None = None,
        history_context: str | None = None,
    ) -> RAGResponse:
        del conversation_id, history_context
        self.calls.append((request, user_id, tenant_id))
        source = RetrievedChunk(
            chunk=TextChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                tenant_id=tenant_id,
                content="Transformer maximum safe temperature is 85C.",
                token_count=8,
                chunk_index=0,
                metadata={"file_name": "manual.txt", "page": 12},
            ),
            dense_score=0.8,
            sparse_score=0.7,
            fusion_score=0.75,
            rerank_score=0.95,
        )
        return RAGResponse(
            query_id="q-openai",
            answer=f"Answer based on context: {request.query}",
            sources=[source],
            latency_breakdown={
                "embedding_ms": 1.0,
                "retrieval_ms": 1.0,
                "rerank_ms": 1.0,
                "llm_ms": 1.0,
            },
            total_latency_ms=4.0,
            model_used="gpt-4o-mini",
            tokens_used=20,
        )

    async def query_stream(
        self,
        request,
        user_id: str,
        tenant_id: str,
        conversation_id: str | None = None,
        history_context: str | None = None,
    ):
        del request, user_id, tenant_id, conversation_id, history_context
        yield 'data: {"token":"Answer"}\n\n'
        yield 'data: {"token":" streaming"}\n\n'
        yield 'data: {"event":"done","query_id":"q-openai","sources":[],"total_latency_ms":2.0}\n\n'


class _OpenAIClient:
    def __init__(self, client: httpx.AsyncClient, fake_pipeline: _FakePipeline) -> None:
        self._client = client
        self.fake_pipeline = fake_pipeline

    async def get(self, *args: Any, **kwargs: Any) -> httpx.Response:
        return await self._client.get(*args, **kwargs)

    async def post(self, *args: Any, **kwargs: Any) -> httpx.Response:
        return await self._client.post(*args, **kwargs)


@pytest_asyncio.fixture
async def openai_client(monkeypatch) -> AsyncIterator[_OpenAIClient]:
    monkeypatch.setenv("OPENWEBUI__SERVICE_KEY", "svc-key")
    monkeypatch.setenv("OPENWEBUI__DEFAULT_TENANT_ID", "tenant-default")
    get_core_settings.cache_clear()
    get_dependency_settings.cache_clear()

    app = create_app()
    fake_pipeline = _FakePipeline()

    async def _override_pipeline():
        return fake_pipeline

    app.dependency_overrides[get_pipeline] = _override_pipeline

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield _OpenAIClient(client, fake_pipeline)

    app.dependency_overrides = {}
    get_core_settings.cache_clear()
    get_dependency_settings.cache_clear()


async def test_list_models_endpoint(openai_client: _OpenAIClient) -> None:
    response = await openai_client.get("/v1/models")
    assert response.status_code == 200
    payload = response.json()
    model_ids = {item["id"] for item in payload["data"]}
    assert {"rag-hybrid", "rag-dense", "rag-sparse"}.issubset(model_ids)


async def test_chat_completions_non_stream(openai_client: _OpenAIClient) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer svc-key"},
        json={
            "model": "rag-hybrid",
            "messages": [{"role": "user", "content": "What is max safe temperature?"}],
            "stream": False,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["message"]["role"] == "assistant"
    assert "citations" in payload
    assert payload["citations"][0]["source"]["name"] == "manual.txt"
    pipeline = openai_client.fake_pipeline
    assert pipeline.calls[0][0].retrieval_mode.value == "hybrid"


async def test_chat_completions_stream(openai_client: _OpenAIClient) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer svc-key"},
        json={
            "model": "rag-hybrid",
            "messages": [{"role": "user", "content": "Stream answer"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "chat.completion.chunk" in body
    assert "[DONE]" in body
    assert "data: " in body
    assert body.endswith("\n\n")


async def test_chat_completions_rejects_missing_auth(openai_client: _OpenAIClient) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        json={
            "model": "rag-hybrid",
            "messages": [{"role": "user", "content": "What is max safe temperature?"}],
            "stream": False,
        },
    )

    assert response.status_code == 401


async def test_chat_completions_rejects_unsupported_model(
    openai_client: _OpenAIClient,
) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer svc-key"},
        json={
            "model": "unknown-model",
            "messages": [{"role": "user", "content": "What is max safe temperature?"}],
            "stream": False,
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported model: unknown-model"


async def test_chat_completions_rejects_missing_user_message(
    openai_client: _OpenAIClient,
) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer svc-key"},
        json={
            "model": "rag-hybrid",
            "messages": [{"role": "assistant", "content": "Hello"}],
            "stream": False,
        },
    )

    assert response.status_code == 422


async def test_chat_completions_accepts_jwt_auth(openai_client: _OpenAIClient) -> None:
    settings = get_core_settings()
    token = create_access_token("user-jwt", "tenant-jwt", UserRole.VIEWER, settings)

    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model": "rag-dense",
            "messages": [{"role": "user", "content": "What is max safe temperature?"}],
            "stream": False,
        },
    )

    assert response.status_code == 200
    pipeline = openai_client.fake_pipeline
    request, user_id, tenant_id = pipeline.calls[-1]
    assert request.retrieval_mode.value == "dense"
    assert user_id == "user-jwt"
    assert tenant_id == "tenant-jwt"


async def test_chat_completions_rejects_jwt_tenant_conflict(
    openai_client: _OpenAIClient,
) -> None:
    settings = get_core_settings()
    token = create_access_token("user-jwt", "tenant-jwt", UserRole.VIEWER, settings)

    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model": "rag-hybrid",
            "messages": [{"role": "user", "content": "What is max safe temperature?"}],
            "metadata": {"tenant_id": "tenant-other"},
            "stream": False,
        },
    )

    assert response.status_code == 401


async def test_chat_completions_passes_metadata_controls(
    openai_client: _OpenAIClient,
) -> None:
    response = await openai_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer svc-key"},
        json={
            "model": "rag-sparse",
            "messages": [
                {"role": "system", "content": "Answer briefly"},
                {"role": "user", "content": [{"type": "text", "text": "What is safe temp?"}]},
            ],
            "metadata": {
                "tenant_id": "tenant-acme",
                "user_id": "openwebui-user",
                "top_k": 99,
                "filters": {"document_type": "manual"},
            },
            "stream": False,
        },
    )

    assert response.status_code == 200
    pipeline = openai_client.fake_pipeline
    request, user_id, tenant_id = pipeline.calls[-1]
    assert request.retrieval_mode.value == "sparse"
    assert request.top_k == 20
    assert request.filters == {"document_type": "manual"}
    assert user_id == "openwebui-user"
    assert tenant_id == "tenant-acme"
