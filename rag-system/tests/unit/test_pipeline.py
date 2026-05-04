"""Unit tests for the RAG pipeline orchestrator."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any, cast

import pytest


pytest.importorskip("structlog")

from app.core.config import Settings
from app.core.exceptions import PermissionError
from app.interfaces.cache import BaseCache
from app.interfaces.reranker import BaseReranker
from app.interfaces.retriever import BaseRetriever
from app.models.api_schemas import QueryRequestSchema
from app.models.domain import RAGResponse, RetrievedChunk, TextChunk
from app.models.enums import RetrievalMode
from app.services.metadata import MetadataService
from app.services.pipeline import AgenticRAGWorkflow


class InMemoryCache(BaseCache):
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        del ttl_seconds
        self._store[key] = value

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)

    async def close(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True


class StubRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.calls = 0
        self.requests: list[Any] = []

    async def search(self, query_request, dense_vector, sparse_vector) -> list[RetrievedChunk]:
        del dense_vector, sparse_vector
        self.calls += 1
        self.requests.append(query_request)
        return list(self._results)

    async def health_check(self) -> bool:
        return True


class SequentialStubRetriever(StubRetriever):
    def __init__(self, result_sets: list[list[RetrievedChunk]]) -> None:
        super().__init__([])
        self._result_sets = result_sets

    async def search(self, query_request, dense_vector, sparse_vector) -> list[RetrievedChunk]:
        del dense_vector, sparse_vector
        self.calls += 1
        self.requests.append(query_request)
        index = min(self.calls - 1, len(self._result_sets) - 1)
        return list(self._result_sets[index])


class StubReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[RetrievedChunk], int]] = []

    async def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        self.calls.append((query, list(candidates), top_k))
        output: list[RetrievedChunk] = []
        for idx, candidate in enumerate(candidates[:top_k]):
            output.append(replace(candidate, rerank_score=1.0 - (idx * 0.1)))
        return output


class GradingLLM:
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
        del context, max_tokens, temperature
        self.generate_calls += 1
        self.prompts.append(query)
        if "retrieval relevance grader" in system_prompt:
            return '{"relevant": false, "reason": "missing answer"}'
        if "rewrite search queries" in system_prompt:
            return "rewritten retrieval query"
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
        yield f"Answer based on context: {query}"


class StubGraphService:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results
        self.calls = 0

    async def retrieve(self, query_request, query: str) -> list[RetrievedChunk]:
        del query_request, query
        self.calls += 1
        return list(self.results)


class StubMetadataService:
    def __init__(self, *, existing_tenant: str = "tenant-acme") -> None:
        self.existing_tenant = existing_tenant
        self.logged = 0

    async def verify_tenant(self, tenant_id: str) -> bool:
        return tenant_id == self.existing_tenant

    async def log_query(self, query_request, response) -> None:
        del query_request, response
        self.logged += 1


def _chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=TextChunk(
            chunk_id=chunk_id,
            document_id="doc-1",
            tenant_id="tenant-acme",
            content=f"source content {chunk_id}",
            token_count=20,
            chunk_index=0,
            metadata={"section": "test"},
        ),
        dense_score=0.8,
        sparse_score=0.7,
        fusion_score=0.75,
    )


def _request(tenant_id: str = "tenant-acme") -> QueryRequestSchema:
    return QueryRequestSchema(
        query="What does the source document say?",
        tenant_id=tenant_id,
        top_k=3,
        retrieval_mode=RetrievalMode.HYBRID,
        filters={},
        stream=False,
    )


def _pipeline(
    *,
    retrieval_results: list[RetrievedChunk],
    mock_embedding_service,
    mock_llm_service,
    reranker: StubReranker | None = None,
    graph_service=None,
) -> tuple[AgenticRAGWorkflow, StubRetriever, StubReranker, StubMetadataService, InMemoryCache]:
    settings = Settings()
    cache = InMemoryCache()
    retriever = StubRetriever(retrieval_results)
    actual_reranker = reranker or StubReranker()
    metadata = StubMetadataService()

    pipeline = AgenticRAGWorkflow(
        embedding_service=mock_embedding_service,
        retrieval_service=cast(BaseRetriever, retriever),
        rerank_service=cast(BaseReranker, actual_reranker),
        llm_service=mock_llm_service,
        metadata_service=cast(MetadataService, metadata),
        cache=cache,
        settings=settings,
        graph_service=graph_service,
    )
    return pipeline, retriever, actual_reranker, metadata, cache


async def test_pipeline_returns_rag_response(mock_embedding_service, mock_llm_service) -> None:
    """Full pipeline returns RAGResponse with answer and sources."""
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1"), _chunk("c2")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    response = await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert isinstance(response, RAGResponse)
    assert response.answer
    assert response.sources


async def test_pipeline_uses_cache_on_second_call(mock_embedding_service, mock_llm_service) -> None:
    """Second identical query returns cached response (LLM not called)."""
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    request = _request()

    first = await pipeline.query(request, user_id="user-1", tenant_id="tenant-acme")
    await asyncio.sleep(0.05)
    second = await pipeline.query(request, user_id="user-1", tenant_id="tenant-acme")

    assert first.answer == second.answer
    assert mock_llm_service.generate_calls == 1


async def test_pipeline_handles_zero_retrieval_results(
    mock_embedding_service, mock_llm_service
) -> None:
    """When retrieval returns [], answer contains 'not found' message."""
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    response = await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert "not find" in response.answer.lower()
    assert response.sources == []


async def test_pipeline_latency_breakdown_has_all_keys(
    mock_embedding_service, mock_llm_service
) -> None:
    """latency_breakdown contains embedding_ms, retrieval_ms, rerank_ms, llm_ms."""
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1"), _chunk("c2")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    response = await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert {"embedding_ms", "retrieval_ms", "rerank_ms", "llm_ms"}.issubset(
        response.latency_breakdown
    )


async def test_cross_tenant_query_raises_permission_error(
    mock_embedding_service, mock_llm_service
) -> None:
    """Querying another tenant's data raises PermissionError."""
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    with pytest.raises(PermissionError):
        await pipeline.query(
            _request(tenant_id="tenant-other"), user_id="user-1", tenant_id="tenant-acme"
        )


async def test_pipeline_stream_yields_valid_sse_events(
    mock_embedding_service, mock_llm_service
) -> None:
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    events = [
        event
        async for event in pipeline.query_stream(
            _request(), user_id="user-1", tenant_id="tenant-acme"
        )
    ]

    assert any(event.startswith("data: ") and event.endswith("\n\n") for event in events)
    assert any('"event": "done"' in event for event in events)
    assert events[-1] == "data: [DONE]\n\n"
    assert mock_llm_service.stream_calls == 1


async def test_pipeline_stream_uses_cached_response(
    mock_embedding_service, mock_llm_service
) -> None:
    pipeline, retriever, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )
    request = _request()

    await pipeline.query(request, user_id="user-1", tenant_id="tenant-acme")
    await asyncio.sleep(0.05)
    events = [
        event
        async for event in pipeline.query_stream(request, user_id="user-1", tenant_id="tenant-acme")
    ]

    assert events[-1] == "data: [DONE]\n\n"
    assert retriever.calls == 1
    assert mock_llm_service.stream_calls == 0


async def test_pipeline_query_rewrite_changes_retrieval_query(
    mock_embedding_service, mock_llm_service
) -> None:
    pipeline, retriever, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )
    pipeline._settings.retrieval.enable_query_rewrite = True

    await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert retriever.requests[0].transformed_query is not None
    assert mock_llm_service.generate_calls == 2


async def test_pipeline_includes_history_context_in_llm_query(
    mock_embedding_service, mock_llm_service
) -> None:
    pipeline, _, _, _, _ = _pipeline(
        retrieval_results=[_chunk("c1")],
        mock_embedding_service=mock_embedding_service,
        mock_llm_service=mock_llm_service,
    )

    await pipeline.query(
        _request(),
        user_id="user-1",
        tenant_id="tenant-acme",
        conversation_id="chat-1",
        history_context="assistant: previous answer",
    )

    assert "Conversation context:" in mock_llm_service.prompts[-1]
    assert "assistant: previous answer" in mock_llm_service.prompts[-1]


async def test_pipeline_crag_rewrites_and_retries(mock_embedding_service) -> None:
    settings = Settings()
    settings.retrieval.enable_crag = True
    settings.retrieval.max_retrieval_attempts = 2
    cache = InMemoryCache()
    retriever = SequentialStubRetriever([[_chunk("c0")], [_chunk("c1")]])
    reranker = StubReranker()
    llm = GradingLLM()
    metadata = StubMetadataService()
    pipeline = AgenticRAGWorkflow(
        embedding_service=mock_embedding_service,
        retrieval_service=cast(BaseRetriever, retriever),
        rerank_service=cast(BaseReranker, reranker),
        llm_service=cast(Any, llm),
        metadata_service=cast(MetadataService, metadata),
        cache=cache,
        settings=settings,
    )

    response = await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert response.sources
    assert retriever.calls == 2
    assert retriever.requests[-1].transformed_query == "rewritten retrieval query"


async def test_pipeline_fuses_graph_candidates(mock_embedding_service, mock_llm_service) -> None:
    settings = Settings()
    settings.graph.enabled = True
    cache = InMemoryCache()
    reranker = StubReranker()
    retriever = StubRetriever([_chunk("vector-c1")])
    graph_service = StubGraphService([_chunk("graph-c1")])
    metadata = StubMetadataService()
    pipeline = AgenticRAGWorkflow(
        embedding_service=mock_embedding_service,
        retrieval_service=cast(BaseRetriever, retriever),
        rerank_service=cast(BaseReranker, reranker),
        llm_service=mock_llm_service,
        metadata_service=cast(MetadataService, metadata),
        cache=cache,
        settings=settings,
        graph_service=graph_service,
    )

    response = await pipeline.query(_request(), user_id="user-1", tenant_id="tenant-acme")

    assert graph_service.calls == 1
    assert {source.chunk.chunk_id for source in response.sources} == {"vector-c1", "graph-c1"}
    assert len(reranker.calls[0][1]) == 2
