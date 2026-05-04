"""Core package."""

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AuthError,
    CacheError,
    ChunkingError,
    DatabaseError,
    DocumentNotFoundError,
    DocumentParseError,
    DuplicateDocumentError,
    EmbeddingError,
    IngestionError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    PermissionError,
    RAGBaseException,
    RerankError,
    RetrievalError,
    TenantNotFoundError,
)
from app.core.logging import get_logger, setup_logging


__all__ = [
    "get_settings",
    "Settings",
    "get_logger",
    "setup_logging",
    "RAGBaseException",
    "RetrievalError",
    "EmbeddingError",
    "RerankError",
    "LLMError",
    "LLMTimeoutError",
    "LLMRateLimitError",
    "IngestionError",
    "DocumentParseError",
    "ChunkingError",
    "DuplicateDocumentError",
    "AuthError",
    "PermissionError",
    "DocumentNotFoundError",
    "TenantNotFoundError",
    "CacheError",
    "DatabaseError",
]
