"""Unit tests for reranking behavior."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast

import pytest


pytest.importorskip("sentence_transformers")

from app.core.exceptions import RerankError
from app.models.domain import RetrievedChunk, TextChunk
from app.services.rerank import RerankService


def _candidate(idx: int) -> RetrievedChunk:
    chunk = TextChunk(
        chunk_id=f"chunk-{idx}",
        document_id="doc-1",
        tenant_id="tenant-acme",
        content=f"candidate content {idx}",
        token_count=8,
        chunk_index=idx,
        metadata={},
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_score=0.5,
        sparse_score=0.4,
        fusion_score=0.45,
    )


@pytest.fixture
def rerank_service() -> Iterator[RerankService]:
    service = cast(Any, RerankService.__new__(RerankService))
    service._rerank_settings = SimpleNamespace(batch_size=64)
    service._executor = ThreadPoolExecutor(max_workers=1)
    object.__setattr__(
        service,
        "_score_batch",
        lambda pairs: [float(i) for i, _ in enumerate(pairs)],
    )
    try:
        yield cast(RerankService, service)
    finally:
        service._executor.shutdown(wait=False)


async def test_rerank_returns_top_k(rerank_service: RerankService) -> None:
    """Output length equals requested top_k."""
    candidates = [_candidate(i) for i in range(5)]

    ranked = await rerank_service.rerank("test query", candidates, top_k=3)

    assert len(ranked) == 3


async def test_rerank_scores_populated(rerank_service: RerankService) -> None:
    """All returned chunks have rerank_score set (not None)."""
    candidates = [_candidate(i) for i in range(4)]

    ranked = await rerank_service.rerank("test query", candidates, top_k=4)

    assert all(item.rerank_score is not None for item in ranked)


async def test_rerank_empty_input(rerank_service: RerankService) -> None:
    """Empty candidate list returns empty list without exception."""
    ranked = await rerank_service.rerank("query", [], top_k=5)
    assert ranked == []


async def test_rerank_order_is_descending(rerank_service: RerankService) -> None:
    """Results are sorted highest to lowest rerank_score."""
    candidates = [_candidate(i) for i in range(6)]

    ranked = await rerank_service.rerank("test query", candidates, top_k=6)
    scores = [item.rerank_score for item in ranked if item.rerank_score is not None]

    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


async def test_rerank_does_not_mutate_original_candidates(rerank_service: RerankService) -> None:
    candidates = [_candidate(i) for i in range(3)]

    ranked = await rerank_service.rerank("test query", candidates, top_k=2)

    assert all(candidate.rerank_score is None for candidate in candidates)
    assert len(ranked) == 2


async def test_rerank_wraps_scoring_errors(rerank_service: RerankService) -> None:
    object.__setattr__(
        rerank_service,
        "_score_batch",
        lambda _pairs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RerankError, match="Cross-encoder reranking failed"):
        await rerank_service.rerank("test query", [_candidate(1)], top_k=1)
