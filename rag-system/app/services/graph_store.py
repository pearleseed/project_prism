"""Property graph indexing and retrieval helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

import structlog

from app.core.config import Settings
from app.models.domain import QueryRequest, RetrievedChunk, TextChunk


logger = structlog.get_logger(__name__)


class GraphStoreService:
    """Tenant-aware LlamaIndex PropertyGraphIndex facade.

    The service is disabled by default. When enabled, it lazily initializes a
    graph store backend so normal vector-only deployments do not import optional
    graph dependencies during startup.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._graph = settings.graph
        self._store: Any | None = None
        self._index: Any | None = None
        self._lock = asyncio.Lock()

    async def index_chunks(self, chunks: list[TextChunk]) -> None:
        """Extract and persist graph entities/relations for ingested chunks."""
        if not self._graph.enabled or not chunks:
            return

        index = await self._get_or_create_index()
        documents = [self._document_from_chunk(chunk) for chunk in chunks]

        def _insert() -> None:
            for document in documents:
                index.insert(document)

        try:
            await asyncio.wait_for(
                asyncio.to_thread(_insert),
                timeout=float(self._graph.timeout_seconds),
            )
        except AttributeError:
            # Some LlamaIndex versions expose only construction-time ingestion.
            await self._create_index_from_documents(documents)

    async def retrieve(self, query_request: QueryRequest, query: str) -> list[RetrievedChunk]:
        """Retrieve graph-backed context and enforce tenant isolation."""
        if not self._graph.enabled:
            return []

        index = await self._get_or_create_index()
        retriever = index.as_retriever(include_text=True)

        async_retrieve = getattr(retriever, "aretrieve", None)
        if callable(async_retrieve):
            async_retrieve_call = cast(Callable[[str], Awaitable[list[Any]]], async_retrieve)
            nodes = await async_retrieve_call(query)
        else:
            nodes = await asyncio.to_thread(retriever.retrieve, query)

        results: list[RetrievedChunk] = []
        for position, node_with_score in enumerate(nodes):
            chunk = self._chunk_from_node(node_with_score, query_request)
            if chunk is None or chunk.tenant_id != query_request.tenant_id:
                continue
            score = float(getattr(node_with_score, "score", 0.0) or 0.0)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=None,
                    sparse_score=None,
                    fusion_score=score or max(0.01, 1.0 - (position * 0.01)),
                    rerank_score=None,
                )
            )
        return results

    async def health_check(self) -> bool:
        if not self._graph.enabled:
            return True
        try:
            await self._get_or_create_index()
            return True
        except Exception as exc:  # pragma: no cover - backend-specific
            logger.warning("graph_health_check_failed", error=str(exc))
            return False

    async def _get_or_create_index(self) -> Any:
        if self._index is not None:
            return self._index

        async with self._lock:
            if self._index is not None:
                return self._index

            graph_store = self._get_graph_store()
            from llama_index.core.indices import PropertyGraphIndex

            self._index = await asyncio.to_thread(
                PropertyGraphIndex.from_existing,
                property_graph_store=graph_store,
                embed_kg_nodes=True,
            )
            return self._index

    def _get_graph_store(self) -> Any:
        if self._store is not None:
            return self._store

        if self._graph.backend == "simple":
            from llama_index.core.graph_stores import SimplePropertyGraphStore

            self._store = SimplePropertyGraphStore()
            return self._store

        try:
            from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Graph retrieval is enabled but llama-index Neo4j graph store is unavailable"
            ) from exc

        self._store = Neo4jPropertyGraphStore(
            username=self._graph.neo4j_username,
            password=self._graph.neo4j_password.get_secret_value(),
            url=self._graph.neo4j_url,
        )
        return self._store

    async def _create_index_from_documents(self, documents: list[Any]) -> None:
        from llama_index.core.indices import PropertyGraphIndex

        graph_store = self._get_graph_store()
        self._index = await asyncio.to_thread(
            PropertyGraphIndex.from_documents,
            documents,
            property_graph_store=graph_store,
            embed_kg_nodes=True,
            show_progress=False,
        )

    @staticmethod
    def _document_from_chunk(chunk: TextChunk) -> Any:
        from llama_index.core import Document

        metadata = dict(chunk.metadata)
        metadata.update(
            {
                "tenant_id": chunk.tenant_id,
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "extraction_version": "agentic-rag-v1",
            }
        )
        return Document(text=chunk.content, metadata=metadata, id_=chunk.chunk_id)

    @staticmethod
    def _chunk_from_node(node_with_score: Any, query_request: QueryRequest) -> TextChunk | None:
        node = getattr(node_with_score, "node", node_with_score)
        metadata = dict(getattr(node, "metadata", {}) or {})
        tenant_id = str(metadata.get("tenant_id") or "")
        if tenant_id != query_request.tenant_id:
            return None

        text = getattr(node, "text", None)
        if not isinstance(text, str):
            get_content = getattr(node, "get_content", None)
            text = get_content() if callable(get_content) else ""
        if not isinstance(text, str):
            text = ""
        if not text:
            return None

        chunk_id = str(metadata.get("chunk_id") or getattr(node, "id_", "") or "")
        if not chunk_id:
            return None

        return TextChunk(
            chunk_id=chunk_id,
            document_id=str(metadata.get("document_id") or "graph"),
            tenant_id=tenant_id,
            content=text,
            token_count=max(1, len(text.split())),
            chunk_index=int(metadata.get("chunk_index") or 0),
            metadata={**metadata, "retrieval_source": "graph"},
        )
