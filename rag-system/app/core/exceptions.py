"""
Custom exception hierarchy for the RAG system.

Design principles:
  - All custom exceptions inherit from ``RAGBaseException``.
  - Exceptions carry only semantic meaning — HTTP status mapping is done
    exclusively in the API layer (``app/api/v1/`` handlers).
  - ``CacheError`` is intentionally non-fatal — services catch it, log it,
    and continue without caching.
  - Sub-classing is preferred over ad-hoc ``Exception("message")`` everywhere.

Usage:
    raise DocumentNotFoundError(f"Document {doc_id} not found for tenant {tenant_id}")
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


class RAGBaseException(Exception):
    """Root exception for all RAG system errors.

    All custom exceptions inherit from this to allow blanket catching in tests
    and global error handlers.
    """


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


class RetrievalError(RAGBaseException):
    """Raised when the vector store returns an unexpected error."""


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


class EmbeddingError(RAGBaseException):
    """Raised when the embedding model fails to process a batch."""


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------


class RerankError(RAGBaseException):
    """Raised when the cross-encoder reranker encounters an error."""


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------


class LLMError(RAGBaseException):
    """Base class for all LLM-related errors."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM provider exceeds the configured timeout."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns a rate-limit (429) response."""


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


class IngestionError(RAGBaseException):
    """Base class for all ingestion pipeline errors."""


class DocumentParseError(IngestionError):
    """Raised when Docling (or a fallback parser) cannot parse the file."""


class ChunkingError(IngestionError):
    """Raised when the chunking algorithm produces an invalid result."""


class DuplicateDocumentError(IngestionError):
    """Raised when a document with the same SHA-256 hash already exists for the tenant."""


# ---------------------------------------------------------------------------
# Auth / RBAC
# ---------------------------------------------------------------------------


class AuthError(RAGBaseException):
    """Raised when JWT validation fails (missing, expired, or invalid token)."""


class PermissionError(RAGBaseException):
    """Raised when a user lacks the required RBAC role for an action."""


# ---------------------------------------------------------------------------
# Resource lookups
# ---------------------------------------------------------------------------


class DocumentNotFoundError(RAGBaseException):
    """Raised when a requested document does not exist for the given tenant."""


class TenantNotFoundError(RAGBaseException):
    """Raised when a referenced tenant does not exist or is inactive."""


# ---------------------------------------------------------------------------
# Infrastructure / non-fatal
# ---------------------------------------------------------------------------


class CacheError(RAGBaseException):
    """Raised on Redis connectivity or serialisation failure.

    This is intentionally non-fatal — callers should catch, log, and
    proceed without the cached result rather than surfacing this to users.
    """


class DatabaseError(RAGBaseException):
    """Raised on PostgreSQL connectivity or query failures."""
