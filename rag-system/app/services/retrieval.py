"""
Hybrid Retrieval Service.

Implements ``BaseRetriever``. Executes dense + sparse search against Qdrant,
fuses results via RRF (default) or weighted score combination, enforces
tenant isolation, and applies score thresholding.

All Qdrant calls are retried 3× with exponential backoff via tenacity.
Qdrant calls are bounded by a 10-second asyncio timeout.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Condition,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    Range,
    ScoredPoint,
    SparseVector,
)
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import RetrievalError
from app.interfaces.retriever import BaseRetriever
from app.models.domain import QueryRequest, RetrievedChunk, TextChunk
from app.models.enums import FusionStrategy, RetrievalMode


log = structlog.get_logger(__name__)

QDRANT_TIMEOUT: float = 10.0  # seconds
UPSERT_BATCH_SIZE: int = 100


class RetrievalService(BaseRetriever):
    """Qdrant-backed hybrid retriever with RRF and weighted fusion.

    Multi-tenancy is enforced by always injecting ``tenant_id`` as a MUST
    condition in every Qdrant filter.  No query can escape its tenant boundary.
    """

    def __init__(self, settings: Settings, qdrant_client: AsyncQdrantClient) -> None:
        self._settings = settings
        self._client = qdrant_client
        self._collection = settings.qdrant.collection_name
        self._retrieval = settings.retrieval

    # ------------------------------------------------------------------
    # BaseRetriever implementation
    # ------------------------------------------------------------------

    async def search(
        self,
        query_request: QueryRequest,
        dense_vector: list[float],
        sparse_vector: dict[int, float],
    ) -> list[RetrievedChunk]:
        """Execute hybrid search and return fused, filtered candidates.

        Runs dense and sparse searches in parallel, then fuses via the
        configured strategy (RRF by default).

        Args:
            query_request: Full query context including tenant, filters, thresholds.
            dense_vector: Query embedding from the dense encoder.
            sparse_vector: BM25/SPLADE weights keyed by vocabulary token ID.

        Returns:
            Candidates sorted by fusion_score descending, ≤ top_k_retrieval.

        Raises:
            RetrievalError: On Qdrant communication failure.
        """
        _log = log.bind(
            service="RetrievalService",
            method="search",
            query_id=query_request.query_id,
            tenant_id=query_request.tenant_id,
        )
        _log.info("search_start")

        try:
            filter_ = await self._build_filter(query_request.tenant_id, query_request.filters)
            top_k = query_request.top_k_retrieval

            if query_request.retrieval_mode == RetrievalMode.DENSE:
                dense_results = await self._dense_search(
                    self._collection, dense_vector, top_k, filter_
                )
                sparse_results = []
                fused = self._single_mode_results(dense_results, mode=RetrievalMode.DENSE)
            elif query_request.retrieval_mode == RetrievalMode.SPARSE:
                sparse_results = await self._sparse_search(
                    self._collection, sparse_vector, top_k, filter_
                )
                dense_results = []
                fused = self._single_mode_results(sparse_results, mode=RetrievalMode.SPARSE)
            else:
                # Parallel dense + sparse search
                dense_task = self._dense_search(self._collection, dense_vector, top_k, filter_)
                sparse_task = self._sparse_search(self._collection, sparse_vector, top_k, filter_)

                dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)

                # Fuse results
                if self._retrieval.fusion_strategy == FusionStrategy.WEIGHTED:
                    fused = await self._fuse_weighted(dense_results, sparse_results)
                else:
                    fused = await self._fuse_rrf(
                        dense_results, sparse_results, k=self._retrieval.rrf_k
                    )

            # Apply score threshold
            threshold = query_request.score_threshold
            filtered = [c for c in fused if c.fusion_score >= threshold]

            _log.info(
                "search_success",
                dense_hits=len(dense_results),
                sparse_hits=len(sparse_results),
                fused=len(fused),
                after_threshold=len(filtered),
            )
            return filtered

        except TimeoutError:
            _log.error("search_timeout")
            raise RetrievalError("Qdrant search timed out") from None
        except UnexpectedResponse as exc:
            _log.error("search_qdrant_error", error=str(exc))
            raise RetrievalError(f"Qdrant returned an unexpected response: {exc}") from exc
        except RetrievalError:
            raise
        except Exception as exc:
            _log.error("search_error", error=str(exc))
            raise RetrievalError(f"Retrieval failed: {exc}") from exc

    async def health_check(self) -> bool:
        """Verify the Qdrant collection is reachable.

        Returns:
            True if Qdrant responds; False otherwise.
        """
        try:
            await asyncio.wait_for(
                self._client.collection_exists(self._collection),
                timeout=QDRANT_TIMEOUT,
            )
            return True
        except Exception as exc:
            log.warning("qdrant_health_check_failed", error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Internal search helpers
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _dense_search(
        self,
        collection: str,
        dense_vector: list[float],
        top_k: int,
        filter_: Filter,
    ) -> list[ScoredPoint]:
        """Execute dense COSINE search with retry. Returns raw ScoredPoints."""
        response = await asyncio.wait_for(
            self._client.query_points(
                collection_name=collection,
                query=dense_vector,
                using="dense",
                query_filter=filter_,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            ),
            timeout=QDRANT_TIMEOUT,
        )
        return response.points

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _sparse_search(
        self,
        collection: str,
        sparse_vector: dict[int, float],
        top_k: int,
        filter_: Filter,
    ) -> list[ScoredPoint]:
        """Execute sparse (BM25) search with retry. Returns raw ScoredPoints."""
        indices = list(sparse_vector.keys())
        values = [sparse_vector[i] for i in indices]

        response = await asyncio.wait_for(
            self._client.query_points(
                collection_name=collection,
                query=SparseVector(indices=indices, values=values),
                using="sparse",
                query_filter=filter_,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            ),
            timeout=QDRANT_TIMEOUT,
        )
        return response.points

    # ------------------------------------------------------------------
    # Fusion strategies
    # ------------------------------------------------------------------

    def _single_mode_results(
        self,
        points: list[ScoredPoint],
        mode: RetrievalMode,
    ) -> list[RetrievedChunk]:
        """Convert one search list to RetrievedChunk results without hybrid fusion."""
        chunks = [
            self._make_retrieved_chunk(
                chunk_id=str(point.id),
                point=point,
                dense_score=point.score if mode == RetrievalMode.DENSE else None,
                sparse_score=point.score if mode == RetrievalMode.SPARSE else None,
                fusion_score=point.score,
            )
            for point in points
        ]
        chunks.sort(key=lambda item: item.fusion_score, reverse=True)
        return chunks

    async def _fuse_rrf(
        self,
        dense_results: list[ScoredPoint],
        sparse_results: list[ScoredPoint],
        k: int = 60,
    ) -> list[RetrievedChunk]:
        """Reciprocal Rank Fusion.

        RRF score formula: ``1 / (k + rank + 1)``
        where rank is 0-based position in each result list.

        Returns:
            RetrievedChunks sorted by rrf_score descending.
        """

        def _rrf_score(rank: int, k: int = 60) -> float:
            return 1.0 / (k + rank + 1)

        # Map chunk_id → (rrf_accumulated, dense_score, sparse_score, point)
        scores: dict[str, dict] = defaultdict(
            lambda: {"rrf": 0.0, "dense_score": None, "sparse_score": None, "point": None}
        )

        for rank, point in enumerate(dense_results):
            cid = str(point.id)
            scores[cid]["rrf"] += _rrf_score(rank, k)
            scores[cid]["dense_score"] = point.score
            if scores[cid]["point"] is None:
                scores[cid]["point"] = point

        for rank, point in enumerate(sparse_results):
            cid = str(point.id)
            scores[cid]["rrf"] += _rrf_score(rank, k)
            scores[cid]["sparse_score"] = point.score
            if scores[cid]["point"] is None:
                scores[cid]["point"] = point

        sorted_items = sorted(scores.items(), key=lambda x: x[1]["rrf"], reverse=True)
        return [
            self._make_retrieved_chunk(
                chunk_id=cid,
                point=data["point"],
                dense_score=data["dense_score"],
                sparse_score=data["sparse_score"],
                fusion_score=data["rrf"],
            )
            for cid, data in sorted_items
        ]

    async def _fuse_weighted(
        self,
        dense_results: list[ScoredPoint],
        sparse_results: list[ScoredPoint],
        alpha: float = 0.7,
    ) -> list[RetrievedChunk]:
        """Weighted score fusion.

        Normalises dense and sparse scores to [0, 1] independently, then
        combines: ``fusion = alpha * dense_norm + (1 - alpha) * sparse_norm``.

        Args:
            alpha: Weight applied to dense scores (default from settings).
        """
        alpha = self._retrieval.dense_weight

        def _normalise(points: list[ScoredPoint]) -> dict[str, float]:
            if not points:
                return {}
            scores = [p.score for p in points]
            min_s, max_s = min(scores), max(scores)
            denom = max_s - min_s if max_s != min_s else 1.0
            return {str(p.id): (p.score - min_s) / denom for p in points}

        dense_norm = _normalise(dense_results)
        sparse_norm = _normalise(sparse_results)

        all_ids = set(dense_norm) | set(sparse_norm)
        all_points: dict[str, ScoredPoint] = {}
        for p in dense_results:
            all_points[str(p.id)] = p
        for p in sparse_results:
            if str(p.id) not in all_points:
                all_points[str(p.id)] = p

        chunks: list[RetrievedChunk] = []
        for cid in all_ids:
            d_score = dense_norm.get(cid, 0.0)
            s_score = sparse_norm.get(cid, 0.0)
            fusion = alpha * d_score + (1 - alpha) * s_score
            point = all_points[cid]
            chunks.append(
                self._make_retrieved_chunk(
                    chunk_id=cid,
                    point=point,
                    dense_score=d_score if cid in dense_norm else None,
                    sparse_score=s_score if cid in sparse_norm else None,
                    fusion_score=fusion,
                )
            )

        chunks.sort(key=lambda c: c.fusion_score, reverse=True)
        return chunks

    # ------------------------------------------------------------------
    # Filter builder
    # ------------------------------------------------------------------

    async def _build_filter(self, tenant_id: str, filters: dict) -> Filter:
        """Build a Qdrant Filter that ALWAYS includes tenant_id isolation.

        Supported user filter shapes:
        - ``{"year": 2023}``              → MatchValue (eq)
        - ``{"year": {"gte": 2020}}``     → Range
        - ``{"tags": ["a", "b"]}``        → MatchAny (in)
        - ``{"status": {"ne": "draft"}}`` → must_not MatchValue

        Args:
            tenant_id: Current tenant — always added as MUST condition.
            filters: User-supplied metadata filters dict.

        Returns:
            A Qdrant ``Filter`` with tenant isolation enforced.
        """
        must_conditions: list[Condition] = [
            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))
        ]
        must_not_conditions: list[Condition] = []

        for field, value in filters.items():
            if isinstance(value, list):
                # in operator
                must_conditions.append(FieldCondition(key=field, match=MatchAny(any=value)))
            elif isinstance(value, dict):
                # Range or ne operator
                if "ne" in value:
                    must_not_conditions.append(
                        FieldCondition(key=field, match=MatchValue(value=value["ne"]))
                    )
                else:
                    range_kwargs: dict = {}
                    if "gt" in value:
                        range_kwargs["gt"] = value["gt"]
                    if "gte" in value:
                        range_kwargs["gte"] = value["gte"]
                    if "lt" in value:
                        range_kwargs["lt"] = value["lt"]
                    if "lte" in value:
                        range_kwargs["lte"] = value["lte"]
                    if range_kwargs:
                        must_conditions.append(
                            FieldCondition(key=field, range=Range(**range_kwargs))
                        )
            else:
                # eq operator (scalar value)
                must_conditions.append(FieldCondition(key=field, match=MatchValue(value=value)))

        return Filter(
            must=must_conditions,
            must_not=must_not_conditions if must_not_conditions else None,
        )

    # ------------------------------------------------------------------
    # Ingestion helpers
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def upsert_chunks(self, chunks: list[TextChunk]) -> None:
        """Batch-upsert TextChunks into Qdrant in groups of UPSERT_BATCH_SIZE.

        Each chunk MUST have ``dense_vector`` and ``sparse_vector`` populated
        by the embedding service before calling this method.

        Args:
            chunks: Embedded chunks to store.

        Raises:
            RetrievalError: On Qdrant upsert failure.
        """
        _log = log.bind(service="RetrievalService", method="upsert_chunks", chunk_count=len(chunks))
        _log.info("upsert_start")
        try:
            for batch_start in range(0, len(chunks), UPSERT_BATCH_SIZE):
                batch = chunks[batch_start : batch_start + UPSERT_BATCH_SIZE]
                points: list[PointStruct] = []
                for chunk in batch:
                    if chunk.dense_vector is None or chunk.sparse_vector is None:
                        raise RetrievalError(
                            f"Chunk {chunk.chunk_id} missing dense or sparse vector"
                        )
                    sparse_indices = list(chunk.sparse_vector.keys())
                    sparse_values = [chunk.sparse_vector[i] for i in sparse_indices]
                    points.append(
                        PointStruct(
                            id=str(chunk.chunk_id),
                            vector={
                                "dense": chunk.dense_vector,
                                "sparse": SparseVector(
                                    indices=sparse_indices, values=sparse_values
                                ),
                            },
                            payload={
                                "chunk_id": str(chunk.chunk_id),
                                "document_id": str(chunk.document_id),
                                "tenant_id": str(chunk.tenant_id),
                                "content": chunk.content,
                                "token_count": chunk.token_count,
                                "chunk_index": chunk.chunk_index,
                                "metadata": chunk.metadata,
                            },
                        )
                    )
                await asyncio.wait_for(
                    self._client.upsert(collection_name=self._collection, points=points),
                    timeout=QDRANT_TIMEOUT,
                )
                _log.info("upsert_batch_done", batch_size=len(batch))

            _log.info("upsert_success")
        except RetrievalError:
            raise
        except Exception as exc:
            _log.error("upsert_error", error=str(exc))
            raise RetrievalError(f"Qdrant upsert failed: {exc}") from exc

    async def delete_document(self, document_id: str, tenant_id: str) -> None:
        """Delete all chunks belonging to *document_id* for *tenant_id*.

        Uses payload filtering — does NOT require knowing individual chunk IDs.

        Raises:
            RetrievalError: On Qdrant delete failure.
        """
        _log = log.bind(
            service="RetrievalService",
            method="delete_document",
            document_id=document_id,
            tenant_id=tenant_id,
        )
        _log.info("delete_document_start")
        try:
            filter_ = Filter(
                must=[
                    FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                    FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                ]
            )
            await asyncio.wait_for(
                self._client.delete(
                    collection_name=self._collection,
                    points_selector=filter_,
                ),
                timeout=QDRANT_TIMEOUT,
            )
            _log.info("delete_document_success")
        except Exception as exc:
            _log.error("delete_document_error", error=str(exc))
            raise RetrievalError(f"Qdrant delete failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _make_retrieved_chunk(
        chunk_id: str,
        point: ScoredPoint,
        dense_score: float | None,
        sparse_score: float | None,
        fusion_score: float,
    ) -> RetrievedChunk:
        """Convert a Qdrant ScoredPoint into a domain ``RetrievedChunk``."""
        payload = point.payload or {}
        chunk = TextChunk(
            chunk_id=payload.get("chunk_id", chunk_id),
            document_id=payload.get("document_id", ""),
            tenant_id=payload.get("tenant_id", ""),
            content=payload.get("content", ""),
            token_count=payload.get("token_count", 0),
            chunk_index=payload.get("chunk_index", 0),
            metadata=dict(payload.get("metadata", {})),
        )
        return RetrievedChunk(
            chunk=chunk,
            dense_score=dense_score,
            sparse_score=sparse_score,
            fusion_score=fusion_score,
        )


# --- Extension Points ---
# 1. Replace BM25 sparse with SPLADE: no changes needed here — only the
#    EmbeddingService produces the sparse_vector; the format (dict[int, float])
#    is identical.
# 2. Replace RRF with learned fusion: implement a ``LearnedFusionService`` that
#    takes dense/sparse scores as features and calls a lightweight MLP model.
# 3. Multi-collection routing: override ``_collection`` per-tenant by deriving
#    ``tenant_collection_name(tenant_id) → str`` and using it in all calls.
# 4. Quantised collections: add ``quantization_config`` to ``create_collection``
#    in the client module; no changes required in the service layer.
