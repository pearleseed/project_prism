"""
Embedding Service.

Implements ``BaseEmbedder`` using ``sentence-transformers`` with
``BAAI/bge-large-en-v1.5`` (dense) and ``rank_bm25`` (sparse).
Includes optional Redis embedding cache.

Dense model produces 1024-dimensional COSINE vectors.
Sparse vectors use BM25 term weights mapped to hash-bucketed vocabulary IDs.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import structlog

from app.core.config import Settings
from app.core.exceptions import CacheError, EmbeddingError
from app.interfaces.cache import BaseCache
from app.interfaces.embedder import BaseEmbedder


log = structlog.get_logger(__name__)

# BM25 vocabulary size — token_id = hash(token) % VOCAB_SIZE
VOCAB_SIZE: int = 30_000

# BGE query-side prefix (applied ONLY inside embed_query, not embed_dense)
QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "

# Small seed corpus used to pre-fit BM25 IDF weights at startup.
# This gives the service reasonable IDF values without requiring a full corpus.
_SEED_CORPUS: list[str] = [
    "the quick brown fox jumps over the lazy dog",
    "machine learning models process text and extract features",
    "retrieval augmented generation combines search with language models",
    "documents are chunked into passages for efficient indexing",
    "vector databases store dense and sparse embeddings",
    "information retrieval systems rank passages by relevance",
    "natural language processing enables semantic understanding",
    "transformers attention mechanism captures contextual meaning",
    "question answering systems retrieve relevant context passages",
    "embeddings represent semantic similarity in high dimensional space",
]


def _tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer — keeps it consistent with BM25Okapi."""
    return text.lower().split()


def _term_to_id(term: str) -> int:
    """Map a token string to a stable vocabulary slot via hash bucketing."""
    return int(hashlib.md5(term.encode(), usedforsecurity=False).hexdigest(), 16) % VOCAB_SIZE


class EmbeddingService(BaseEmbedder):
    """SentenceTransformer-based embedder with BM25 sparse support.

    Dense model: BAAI/bge-large-en-v1.5 (1024 dims)
    Sparse: BM25Okapi-based term weights with hash-bucketed vocabulary.

    Caching:
    - Cache key = ``f"emb:dense:{sha256(text)}"`` / ``f"emb:sparse:{sha256(text)}"``
    - Stored as JSON string in Redis
    - TTL from ``settings.redis.embedding_cache_ttl``
    - On CacheError: log warning, skip cache, continue

    Batching:
    - Dense: processed in ``settings.embedding.batch_size`` sized batches
      via ``SentenceTransformer.encode(..., batch_size=N)``
    - Sparse: computed per-batch using BM25 IDF fitted from seed corpus
    """

    def __init__(self, settings: Settings, cache: BaseCache) -> None:
        self._settings = settings
        self._cache = cache
        self._emb_settings = settings.embedding
        self._cache_ttl = settings.redis.embedding_cache_ttl

        # Thread pool for CPU-bound model.encode() calls
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="embedder")

        # Load dense model (eagerly — fail fast at startup)
        log.info("embedding_model_loading", model=self._emb_settings.model_name)
        self._model = SentenceTransformer(
            self._emb_settings.model_name,
            device=self._emb_settings.device,
        )
        log.info("embedding_model_loaded", model=self._emb_settings.model_name)

        # Pre-fit BM25 on seed corpus so IDF weights are available at runtime
        self._bm25 = self._fit_bm25(_SEED_CORPUS)
        self._seed_tokenized = [_tokenize(t) for t in _SEED_CORPUS]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fit_bm25(self, corpus: list[str]) -> BM25Okapi:
        """Fit BM25 IDF on *corpus*."""
        tokenized = [_tokenize(doc) for doc in corpus]
        return BM25Okapi(tokenized)

    def _compute_sparse_for_text(self, text: str) -> dict[int, float]:
        """Compute BM25 sparse weights for a single text.

        Temporarily extends the seed corpus with *text*, scores it against
        the combined corpus using BM25, and normalises the weights to [0, 1].

        Returns:
            Mapping from vocabulary token ID to normalised BM25 weight.
            Zero-weight tokens are omitted.
        """
        tokens = _tokenize(text)
        if not tokens:
            return {}

        # Build a temporary BM25 instance with the text added to seed corpus
        all_docs = self._seed_tokenized + [tokens]
        bm25_tmp = BM25Okapi(all_docs)

        # Build token → weight mapping using the normalised BM25 score
        term_scores: dict[int, float] = {}
        for token in set(tokens):
            term_id = _term_to_id(token)
            # Use get_scores to retrieve individual term contribution
            single_scores = bm25_tmp.get_scores([token])
            raw_weight = float(single_scores[-1])
            if raw_weight > 0:
                term_scores[term_id] = raw_weight

        if not term_scores:
            return {}

        # Normalise to [0, 1] by dividing by max weight
        max_weight = max(term_scores.values())
        if max_weight > 0:
            term_scores = {k: v / max_weight for k, v in term_scores.items()}

        return term_scores

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Synchronous dense encode — runs in thread pool executor."""
        vectors = self._model.encode(
            texts,
            batch_size=self._emb_settings.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cache_key_dense(text: str) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return f"emb:dense:{digest}"

    @staticmethod
    def _cache_key_sparse(text: str) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return f"emb:sparse:{digest}"

    async def _get_cached_dense(self, text: str) -> list[float] | None:
        """Retrieve a cached dense vector. Returns None on miss or CacheError."""
        try:
            raw = await self._cache.get(self._cache_key_dense(text))
            if raw is None:
                return None
            return json.loads(raw)
        except CacheError as exc:
            log.warning("embedding_cache_get_error", vector_type="dense", error=str(exc))
            return None

    async def _set_cached_dense(self, text: str, vector: list[float]) -> None:
        """Persist a dense vector to cache. Silently ignores CacheError."""
        try:
            await self._cache.set(self._cache_key_dense(text), json.dumps(vector), self._cache_ttl)
        except CacheError as exc:
            log.warning("embedding_cache_set_error", vector_type="dense", error=str(exc))

    async def _get_cached_sparse(self, text: str) -> dict[int, float] | None:
        """Retrieve a cached sparse vector. Returns None on miss or CacheError."""
        try:
            raw = await self._cache.get(self._cache_key_sparse(text))
            if raw is None:
                return None
            # JSON keys are always strings; convert back to int
            return {int(k): v for k, v in json.loads(raw).items()}
        except CacheError as exc:
            log.warning("embedding_cache_get_error", vector_type="sparse", error=str(exc))
            return None

    async def _set_cached_sparse(self, text: str, vector: dict[int, float]) -> None:
        """Persist a sparse vector to cache. Silently ignores CacheError."""
        try:
            await self._cache.set(self._cache_key_sparse(text), json.dumps(vector), self._cache_ttl)
        except CacheError as exc:
            log.warning("embedding_cache_set_error", vector_type="sparse", error=str(exc))

    # ------------------------------------------------------------------
    # BaseEmbedder implementation
    # ------------------------------------------------------------------

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        """Produce dense embeddings for a batch of texts.

        Checks the Redis cache for each text individually; falls back to
        model inference for cache misses. Results are cached after inference.

        Args:
            texts: Non-empty list of input strings.

        Returns:
            List of 1024-dimensional float vectors (one per text).

        Raises:
            EmbeddingError: On model inference failure.
        """
        _log = log.bind(service="EmbeddingService", method="embed_dense", text_count=len(texts))
        _log.info("embed_dense_start")
        try:
            results: list[list[float] | None] = [None] * len(texts)
            uncached_indices: list[int] = []

            # Cache lookup pass
            for i, text in enumerate(texts):
                cached = await self._get_cached_dense(text)
                if cached is not None:
                    results[i] = cached
                else:
                    uncached_indices.append(i)

            # Batch inference for cache misses
            if uncached_indices:
                uncached_texts = [texts[i] for i in uncached_indices]
                loop = asyncio.get_event_loop()
                vectors = await loop.run_in_executor(
                    self._executor, self._encode_batch, uncached_texts
                )
                for idx, vec in zip(uncached_indices, vectors, strict=True):
                    results[idx] = vec
                    await self._set_cached_dense(texts[idx], vec)

            if any(result is None for result in results):
                raise EmbeddingError("Dense embedding returned incomplete results")

            _log.info("embed_dense_success", cached=len(texts) - len(uncached_indices))
            return [result for result in results if result is not None]

        except EmbeddingError:
            raise
        except Exception as exc:
            _log.error("embed_dense_error", error=str(exc))
            raise EmbeddingError(f"Dense embedding failed: {exc}") from exc

    async def embed_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        """Produce sparse BM25 weights for a batch of texts.

        Checks Redis cache per text; falls back to BM25 computation for misses.

        Args:
            texts: Non-empty list of input strings.

        Returns:
            List of sparse dicts (token_id → normalised weight, zero-weight omitted).

        Raises:
            EmbeddingError: On unexpected computation failure.
        """
        _log = log.bind(service="EmbeddingService", method="embed_sparse", text_count=len(texts))
        _log.info("embed_sparse_start")
        try:
            results: list[dict[int, float] | None] = [None] * len(texts)
            uncached_indices: list[int] = []

            for i, text in enumerate(texts):
                cached = await self._get_cached_sparse(text)
                if cached is not None:
                    results[i] = cached
                else:
                    uncached_indices.append(i)

            # Compute sparse for cache misses (CPU-bound, offload to executor)
            if uncached_indices:
                loop = asyncio.get_event_loop()
                for idx in uncached_indices:
                    text = texts[idx]
                    vec = await loop.run_in_executor(
                        self._executor, self._compute_sparse_for_text, text
                    )
                    results[idx] = vec
                    await self._set_cached_sparse(text, vec)

            if any(result is None for result in results):
                raise EmbeddingError("Sparse embedding returned incomplete results")

            _log.info("embed_sparse_success", cached=len(texts) - len(uncached_indices))
            return [result for result in results if result is not None]

        except EmbeddingError:
            raise
        except Exception as exc:
            _log.error("embed_sparse_error", error=str(exc))
            raise EmbeddingError(f"Sparse embedding failed: {exc}") from exc

    async def embed_query(self, query: str) -> tuple[list[float], dict[int, float]]:
        """Convenience method: embed a single query for retrieval.

        Applies the BGE query prefix to the dense model input only.
        The prefix improves retrieval performance for asymmetric search.

        Args:
            query: Raw user query string.

        Returns:
            Tuple of (dense_vector, sparse_vector).

        Raises:
            EmbeddingError: On model or BM25 failure.
        """
        _log = log.bind(service="EmbeddingService", method="embed_query")
        _log.info("embed_query_start")

        # Apply BGE query prefix for dense only
        prefixed = f"{QUERY_PREFIX}{query}"

        dense_list, sparse_list = await asyncio.gather(
            self.embed_dense([prefixed]),
            self.embed_sparse([query]),  # No prefix for sparse
        )

        _log.info("embed_query_success")
        return dense_list[0], sparse_list[0]

    @property
    def dense_dimension(self) -> int:
        """Dimensionality of dense embeddings (1024 for BAAI/bge-large-en-v1.5)."""
        return self._emb_settings.dense_dimension

    async def close(self) -> None:
        """Shut down the thread pool executor gracefully."""
        self._executor.shutdown(wait=False)


# --- Extension Points ---
# 1. Replace BM25 with SPLADE: implement a ``SpladeSparseEncoder`` that wraps
#    the ``naver/efficient-splade-VI-BT-large-query`` model and swap out
#    ``_compute_sparse_for_text``.
# 2. Replace dense model with Cohere Embed v3 or OpenAI text-embedding-3-large:
#    implement ``CohereEmbedder(BaseEmbedder)`` that calls the Cohere API async.
# 3. Multi-GPU batching: replace ``ThreadPoolExecutor`` with
#    ``concurrent.futures.ProcessPoolExecutor`` and use ``model.encode`` with
#    ``device_map="auto"`` for automatic multi-GPU distribution.
# 4. Persistent BM25 corpus: serialise the fitted BM25 model to disk using
#    ``pickle`` at shutdown and reload at startup, initialised from indexed docs.
