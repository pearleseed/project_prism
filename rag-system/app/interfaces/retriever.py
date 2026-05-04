"""
Abstract BaseRetriever contract.

All concrete retriever implementations (QdrantRetriever, etc.) MUST inherit
from this class and implement both methods. The pipeline orchestrator depends
only on this interface, enabling swap-out without touching business logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.models.domain import QueryRequest, RetrievedChunk


class BaseRetriever(ABC):
    """Contract for hybrid (dense + sparse) vector search.

    Implementations are responsible for:
    - Applying ``query_request.tenant_id`` as a mandatory payload filter
    - Applying any additional filters from ``query_request.filters``
    - Enforcing ``query_request.score_threshold`` on fusion scores
    - Returning at most ``query_request.top_k_retrieval`` candidates

    The concrete implementation decides which fusion strategy to use
    (RRF vs. weighted) based on ``settings.retrieval.fusion_strategy``.
    """

    @abstractmethod
    async def search(
        self,
        query_request: QueryRequest,
        dense_vector: list[float],
        sparse_vector: dict[int, float],
    ) -> list[RetrievedChunk]:
        """Execute hybrid search and return fused, filtered candidates.

        Args:
            query_request: Full query context including tenant, filters, thresholds.
            dense_vector: Query embedding from the dense encoder (e.g. BGE).
            sparse_vector: Query BM25/SPLADE weights keyed by vocabulary token ID.

        Returns:
            Candidates sorted by ``fusion_score`` descending, length ≤ top_k_retrieval.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify the vector store is reachable.

        Returns:
            True if the backend is healthy; False otherwise.
        """
        ...
