"""
Abstract BaseReranker contract.

Cross-encoder rerankers are computationally heavier than bi-encoder embeddings
but substantially improve precision. The contract enforces immutability of the
input list and consistent population of ``rerank_score``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.models.domain import RetrievedChunk


class BaseReranker(ABC):
    """Contract for cross-encoder reranking.

    Implementations MUST:
    - Return exactly ``top_k`` chunks (or fewer if candidates < top_k).
    - Sort the return list by ``rerank_score`` descending.
    - Set ``RetrievedChunk.rerank_score`` on every returned item.
    - NOT mutate the original ``candidates`` list.
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score and rank candidates using a cross-encoder model.

        Args:
            query: Raw or transformed user query string.
            candidates: Retrieval-stage candidates (may be a large list, e.g. 200).
            top_k: Number of top-scored candidates to return.

        Returns:
            New list (copy) of the top ``top_k`` candidates sorted by
            ``rerank_score`` descending. The original ``candidates`` list is
            left unmodified.
        """
        ...
