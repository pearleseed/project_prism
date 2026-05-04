"""Unit tests for the embedding service (Phase 2)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from app.core.config import Settings
from app.services.embedding import QUERY_PREFIX, EmbeddingService, _term_to_id, _tokenize


class TestBaseEmbedder:
    """Verify the BaseEmbedder contract."""

    def test_base_embedder_is_abstract(self) -> None:
        from app.interfaces.embedder import BaseEmbedder

        assert "embed_dense" in BaseEmbedder.__abstractmethods__
        assert "embed_sparse" in BaseEmbedder.__abstractmethods__
        assert "dense_dimension" in BaseEmbedder.__abstractmethods__

    def test_cannot_instantiate_abstract_embedder(self) -> None:
        from app.interfaces.embedder import BaseEmbedder

        with pytest.raises(TypeError):
            BaseEmbedder()  # type: ignore[abstract]


def _embedding_service(cache: Any) -> EmbeddingService:
    service = EmbeddingService.__new__(EmbeddingService)
    settings = Settings()
    service._settings = settings
    service._cache = cache
    object.__setattr__(service, "_emb_settings", SimpleNamespace(batch_size=2, dense_dimension=3))
    service._cache_ttl = 60
    service._executor = ThreadPoolExecutor(max_workers=1)
    return service


def test_tokenize_lowercases_and_splits() -> None:
    assert _tokenize("Transformer TEMP Limit") == ["transformer", "temp", "limit"]


def test_term_to_id_is_stable() -> None:
    first = _term_to_id("transformer")
    second = _term_to_id("transformer")

    assert first == second
    assert 0 <= first < 30_000


async def test_dense_embedding_cache_hit_avoids_encoder(in_memory_cache) -> None:
    service = _embedding_service(in_memory_cache)
    expected = [0.1, 0.2, 0.3]
    await service._set_cached_dense("cached", expected)

    def _raise_if_called(_texts: list[str]) -> list[list[float]]:
        raise AssertionError("encoder should not run for a cache hit")

    object.__setattr__(service, "_encode_batch", _raise_if_called)

    try:
        assert await service.embed_dense(["cached"]) == [expected]
    finally:
        await service.close()


async def test_dense_embedding_cache_miss_is_persisted(in_memory_cache) -> None:
    service = _embedding_service(in_memory_cache)
    object.__setattr__(
        service, "_encode_batch", lambda texts: [[float(len(text))] * 3 for text in texts]
    )

    try:
        vectors = await service.embed_dense(["miss"])
        cached = await service._get_cached_dense("miss")
    finally:
        await service.close()

    assert vectors == [[4.0, 4.0, 4.0]]
    assert cached == [4.0, 4.0, 4.0]


async def test_sparse_embedding_json_cache_round_trip(in_memory_cache) -> None:
    service = _embedding_service(in_memory_cache)
    expected = {101: 0.8, 202: 0.2}

    await service._set_cached_sparse("cached sparse", expected)

    try:
        assert await service._get_cached_sparse("cached sparse") == expected
    finally:
        await service.close()


async def test_embed_query_prefixes_dense_only(in_memory_cache) -> None:
    service = _embedding_service(in_memory_cache)
    dense_inputs: list[list[str]] = []
    sparse_inputs: list[list[str]] = []

    async def _embed_dense(self: EmbeddingService, texts: list[str]) -> list[list[float]]:
        del self
        dense_inputs.append(texts)
        return [[1.0, 0.0, 0.0]]

    async def _embed_sparse(self: EmbeddingService, texts: list[str]) -> list[dict[int, float]]:
        del self
        sparse_inputs.append(texts)
        return [{7: 1.0}]

    object.__setattr__(service, "embed_dense", MethodType(_embed_dense, service))
    object.__setattr__(service, "embed_sparse", MethodType(_embed_sparse, service))

    try:
        dense, sparse = await service.embed_query("What is the limit?")
    finally:
        await service.close()

    assert dense == [1.0, 0.0, 0.0]
    assert sparse == {7: 1.0}
    assert dense_inputs == [[f"{QUERY_PREFIX}What is the limit?"]]
    assert sparse_inputs == [["What is the limit?"]]
