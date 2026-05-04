"""Unit tests for retrieval behavior."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import AsyncMock

import pytest


pytest.importorskip("qdrant_client")

from qdrant_client.models import FieldCondition, MatchValue, ScoredPoint

from app.core.config import Settings
from app.core.exceptions import RetrievalError
from app.models.domain import QueryRequest
from app.models.enums import FusionStrategy, RetrievalMode
from app.services.retrieval import RetrievalService


def _scored_point(chunk_id: str, score: float) -> ScoredPoint:
    return ScoredPoint(
        id=chunk_id,
        version=1,
        score=score,
        payload={
            "chunk_id": chunk_id,
            "document_id": f"doc-{chunk_id}",
            "tenant_id": "tenant-acme",
            "content": f"content for {chunk_id}",
            "token_count": 10,
            "chunk_index": 0,
        },
        vector=None,
    )


def _query_request(
    *,
    score_threshold: float = 0.0,
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
) -> QueryRequest:
    return QueryRequest(
        query_id="q-1",
        tenant_id="tenant-acme",
        user_id="user-1",
        raw_query="what is overheating",
        retrieval_mode=retrieval_mode,
        top_k_retrieval=10,
        top_k_rerank=5,
        filters={},
        score_threshold=score_threshold,
    )


def _service() -> RetrievalService:
    return RetrievalService(Settings(), AsyncMock())


async def test_rrf_fusion_combines_both_lists() -> None:
    """Both dense and sparse results appear in fused output."""
    service = _service()

    dense = [_scored_point("dense-only", 0.9), _scored_point("shared", 0.8)]
    sparse = [_scored_point("shared", 1.2), _scored_point("sparse-only", 1.0)]

    fused = await service._fuse_rrf(dense, sparse, k=60)
    ids = {item.chunk.chunk_id for item in fused}

    assert {"dense-only", "shared", "sparse-only"}.issubset(ids)


async def test_rrf_scores_higher_for_top_ranked() -> None:
    """Item ranked #1 in both lists has higher fused score than item ranked #10."""
    service = _service()

    dense = [_scored_point(f"p{i}", 1 - (i * 0.01)) for i in range(10)]
    sparse = [_scored_point(f"p{i}", 2 - (i * 0.01)) for i in range(10)]

    fused = await service._fuse_rrf(dense, sparse, k=60)
    scores = {item.chunk.chunk_id: item.fusion_score for item in fused}

    assert scores["p0"] > scores["p9"]


async def test_tenant_filter_always_injected() -> None:
    """Qdrant filter must contain tenant_id regardless of user filters."""
    service = _service()

    filter_ = await service._build_filter(
        "tenant-acme",
        {"document_type": "manual", "year": {"gte": 2020}},
    )

    tenant_conditions = [
        c for c in (filter_.must or []) if isinstance(c, FieldCondition) and c.key == "tenant_id"
    ]
    assert len(tenant_conditions) == 1
    assert tenant_conditions[0].match is not None
    assert cast(MatchValue, tenant_conditions[0].match).value == "tenant-acme"


async def test_range_list_and_ne_filters_are_translated() -> None:
    service = _service()

    filter_ = await service._build_filter(
        "tenant-acme",
        {
            "document_type": ["manual", "policy"],
            "year": {"gte": 2020, "lte": 2024},
            "status": {"ne": "draft"},
        },
    )

    must_keys = {
        condition.key for condition in (filter_.must or []) if isinstance(condition, FieldCondition)
    }
    must_not_keys = {
        condition.key
        for condition in (filter_.must_not or [])
        if isinstance(condition, FieldCondition)
    }

    assert {"tenant_id", "document_type", "year"}.issubset(must_keys)
    assert must_not_keys == {"status"}


async def test_dense_mode_only_runs_dense_search() -> None:
    service = _service()
    sparse = AsyncMock(return_value=[_scored_point("sparse", 1.0)])

    async def _dense_search(*_args, **_kwargs):
        return [_scored_point("dense", 0.91)]

    cast(Any, service)._dense_search = _dense_search
    cast(Any, service)._sparse_search = sparse

    results = await service.search(
        _query_request(retrieval_mode=RetrievalMode.DENSE), [0.1, 0.2], {1: 0.5}
    )

    assert [item.chunk.chunk_id for item in results] == ["dense"]
    assert results[0].dense_score == 0.91
    assert results[0].sparse_score is None
    sparse.assert_not_awaited()


async def test_sparse_mode_only_runs_sparse_search() -> None:
    service = _service()
    dense = AsyncMock(return_value=[_scored_point("dense", 0.91)])

    async def _sparse_search(*_args, **_kwargs):
        return [_scored_point("sparse", 1.2)]

    cast(Any, service)._dense_search = dense
    cast(Any, service)._sparse_search = _sparse_search

    results = await service.search(
        _query_request(retrieval_mode=RetrievalMode.SPARSE), [0.1, 0.2], {1: 0.5}
    )

    assert [item.chunk.chunk_id for item in results] == ["sparse"]
    assert results[0].dense_score is None
    assert results[0].sparse_score == 1.2
    dense.assert_not_awaited()


async def test_weighted_fusion_uses_configured_dense_weight() -> None:
    service = _service()
    service._retrieval.fusion_strategy = FusionStrategy.WEIGHTED
    service._retrieval.dense_weight = 0.75

    dense = [_scored_point("dense-best", 0.9), _scored_point("sparse-best", 0.1)]
    sparse = [_scored_point("sparse-best", 0.9), _scored_point("dense-best", 0.1)]

    fused = await service._fuse_weighted(dense, sparse)

    assert [item.chunk.chunk_id for item in fused] == ["dense-best", "sparse-best"]


async def test_score_threshold_filters_low_scores() -> None:
    """Chunks below score_threshold are excluded from results."""
    service = _service()

    async def _dense_search(*_args, **_kwargs):
        return [_scored_point("high", 0.99), _scored_point("low-a", 0.5)]

    async def _sparse_search(*_args, **_kwargs):
        return [_scored_point("high", 0.88), _scored_point("low-b", 0.4)]

    cast(Any, service)._dense_search = _dense_search
    cast(Any, service)._sparse_search = _sparse_search

    query_request = _query_request(score_threshold=0.02)
    results = await service.search(query_request, [0.1, 0.2], {1: 0.5})

    assert [item.chunk.chunk_id for item in results] == ["high"]


async def test_empty_results_returns_empty_list() -> None:
    """When Qdrant returns nothing, retrieval returns [] without error."""
    service = _service()

    async def _dense_search(*_args, **_kwargs):
        return []

    async def _sparse_search(*_args, **_kwargs):
        return []

    cast(Any, service)._dense_search = _dense_search
    cast(Any, service)._sparse_search = _sparse_search

    results = await service.search(_query_request(), [0.1, 0.2], {1: 0.5})
    assert results == []


async def test_search_wraps_unexpected_errors_as_retrieval_error() -> None:
    service = _service()

    async def _dense_search(*_args, **_kwargs):
        raise RuntimeError("qdrant unavailable")

    async def _sparse_search(*_args, **_kwargs):
        return []

    cast(Any, service)._dense_search = _dense_search
    cast(Any, service)._sparse_search = _sparse_search

    with pytest.raises(RetrievalError, match="Retrieval failed"):
        await service.search(_query_request(), [0.1, 0.2], {1: 0.5})
