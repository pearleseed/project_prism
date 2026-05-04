"""
Qdrant async client wrapper.

Wraps ``qdrant-client`` async API for:
  - Collection creation and verification (dense + sparse vectors, HNSW config)
  - Payload index creation for fast metadata filtering
  - Batch upsert of dense + sparse vectors
  - Hybrid search (dense + sparse)
  - Payload filtering (tenant_id, document_id, metadata)
  - Health check

Use ``create_qdrant_client()`` to build the client from settings.
Use ``ensure_collection_exists()`` at startup to create/verify the collection.
"""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PayloadSchemaType,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)
import structlog

from app.core.config import QdrantSettings
from app.core.exceptions import RetrievalError


log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------


def create_qdrant_client(settings: QdrantSettings) -> AsyncQdrantClient:
    """Build an ``AsyncQdrantClient`` from ``QdrantSettings``.

    Uses gRPC when ``settings.use_grpc`` is True (recommended for batch ops).
    Falls back to REST if gRPC is disabled or unavailable.

    Args:
        settings: The ``QdrantSettings`` section from root ``Settings``.

    Returns:
        A configured ``AsyncQdrantClient``.
    """
    client = AsyncQdrantClient(
        host=settings.host,
        port=settings.port,
        grpc_port=settings.grpc_port,
        prefer_grpc=settings.use_grpc,
        api_key=settings.api_key,
        # Timeouts are enforced at the service layer via asyncio.wait_for;
        # set a generous transport timeout here as a safety net.
        timeout=30,
    )
    log.info(
        "qdrant_client_created",
        host=settings.host,
        port=settings.port,
        grpc=settings.use_grpc,
    )
    return client


def get_qdrant_client(settings: QdrantSettings) -> AsyncQdrantClient:
    """Backward-compatible alias required by the Phase 2 plan."""
    return create_qdrant_client(settings)


# ---------------------------------------------------------------------------
# Collection initialisation
# ---------------------------------------------------------------------------


async def ensure_collection_exists(
    client: AsyncQdrantClient,
    settings: QdrantSettings,
    dense_dimension: int,
) -> None:
    """Create the RAG chunks collection if it does not already exist.

    The collection is configured with:
    - A named dense vector field (``"dense"``) using COSINE distance and HNSW.
    - A named sparse vector field (``"sparse"``) with in-RAM index.
    - Payload indexes on ``tenant_id``, ``document_id``, and ``document_type``
      for fast metadata-based filtering.

    Args:
        client: An initialised ``AsyncQdrantClient``.
        settings: Qdrant settings (collection name, etc.).
        dense_dimension: Dimensionality of dense embeddings (e.g. 1024 for BGE).

    Raises:
        RetrievalError: If collection creation fails unexpectedly.
    """
    collection_name = settings.collection_name

    try:
        exists = await client.collection_exists(collection_name)
        if exists:
            log.info("qdrant_collection_exists", collection=collection_name)
            return

        log.info("qdrant_creating_collection", collection=collection_name)

        # Dense vector configuration
        vectors_config: dict[str, VectorParams] = {
            "dense": VectorParams(
                size=dense_dimension,
                distance=Distance.COSINE,
                on_disk=True,  # Memory-map for large collections
                hnsw_config=HnswConfigDiff(
                    m=16,
                    ef_construct=200,
                    full_scan_threshold=10000,
                ),
            )
        }

        # Sparse vector configuration (BM25 / SPLADE)
        sparse_vectors_config: dict[str, SparseVectorParams] = {
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False),  # Keep sparse index in RAM
            )
        }

        await client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )

        # Create payload indexes for common filter fields
        for field_name in ("tenant_id", "document_id", "document_type"):
            await client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )

        log.info("qdrant_collection_created", collection=collection_name)

    except UnexpectedResponse as exc:
        log.error("qdrant_collection_init_failed", error=str(exc))
        raise RetrievalError(f"Failed to initialise Qdrant collection: {exc}") from exc


# --- Extension Points ---
# 1. Quantization: add ``quantization_config=ScalarQuantization(...)`` to
#    ``create_collection()`` to reduce memory footprint for large collections.
# 2. Collection aliases: use ``client.update_aliases(...)`` to enable
#    zero-downtime re-indexing by swapping the alias to a new collection.
# 3. Multi-collection multi-tenancy: replace the single ``collection_name``
#    with a per-tenant collection name strategy and route queries accordingly.
# 4. Auth: set ``api_key`` in ``QdrantSettings`` and ensure Qdrant is started
#    with ``--api-key`` to enable token-based access control.
