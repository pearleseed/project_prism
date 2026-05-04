"""Unit tests for graph retrieval helpers."""

from __future__ import annotations

from types import SimpleNamespace

from app.models.domain import QueryRequest
from app.services.graph_store import GraphStoreService


def _query_request(tenant_id: str = "tenant-acme") -> QueryRequest:
    return QueryRequest(
        query_id="q-1",
        tenant_id=tenant_id,
        user_id="user-1",
        raw_query="How are these entities related?",
    )


def test_graph_node_conversion_enforces_tenant() -> None:
    node = SimpleNamespace(
        text="Graph context",
        id_="graph-node-1",
        metadata={
            "tenant_id": "tenant-acme",
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "chunk_index": 3,
        },
    )

    chunk = GraphStoreService._chunk_from_node(
        SimpleNamespace(node=node, score=0.9),
        _query_request(),
    )

    assert chunk is not None
    assert chunk.tenant_id == "tenant-acme"
    assert chunk.metadata["retrieval_source"] == "graph"


def test_graph_node_conversion_rejects_cross_tenant_node() -> None:
    node = SimpleNamespace(
        text="Wrong tenant graph context",
        id_="graph-node-1",
        metadata={
            "tenant_id": "tenant-other",
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
        },
    )

    chunk = GraphStoreService._chunk_from_node(
        SimpleNamespace(node=node, score=0.9),
        _query_request(),
    )

    assert chunk is None
