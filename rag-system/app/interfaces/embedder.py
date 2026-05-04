"""
Abstract BaseEmbedder contract.

The embedder is responsible for both dense (bi-encoder) and sparse (BM25/SPLADE)
representations. Keeping them in the same interface simplifies the dependency
graph — the pipeline only needs one embedder instance.

All methods accept batched input to enable efficient GPU/CPU utilization.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Contract for dual-mode text embedding (dense + sparse).

    Implementations handle:
    - Model loading (lazy or eager)
    - Device placement (CPU / CUDA)
    - Batch processing
    - Optional Redis caching (at the concrete level, not the interface)
    """

    @abstractmethod
    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        """Produce dense embeddings for a batch of texts.

        Args:
            texts: One or more input strings. Must be non-empty.

        Returns:
            One embedding vector per input text. Each vector has length
            equal to ``self.dense_dimension``.
        """
        ...

    @abstractmethod
    async def embed_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        """Produce sparse BM25/SPLADE weights for a batch of texts.

        Args:
            texts: One or more input strings.

        Returns:
            One sparse dict per input text. Keys are vocabulary token IDs;
            values are TF-IDF / BM25 weights. Zero-weight tokens are omitted.
        """
        ...

    @property
    @abstractmethod
    def dense_dimension(self) -> int:
        """Dimensionality of the dense embedding space.

        Used when creating/verifying the Qdrant collection vector config.
        For ``BAAI/bge-large-en-v1.5`` this is 1024.
        """
        ...
