"""
Application configuration via pydantic-settings.

All values are loaded from environment variables (or .env file).
Nested settings use the ``__`` delimiter:
    QDRANT__HOST=my-qdrant → settings.qdrant.host = "my-qdrant"
    LLM__API_KEY=sk-xxx    → settings.llm.api_key = SecretStr("sk-xxx")

Example usage:
    from app.core.config import get_settings
    settings = get_settings()
    print(settings.qdrant.host)

The ``get_settings`` function is cached with ``lru_cache`` so that a single
``Settings`` object is created per process — safe for async usage.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, cast

from pydantic import BaseModel, Field, PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models.enums import FusionStrategy, LLMProvider


# ---------------------------------------------------------------------------
# Nested sub-settings (inherit from BaseModel, NOT BaseSettings)
# ---------------------------------------------------------------------------


class QdrantSettings(BaseModel):
    """Connection settings for the Qdrant vector database."""

    host: str = "localhost"
    port: int = 6333
    collection_name: str = "rag_chunks"
    grpc_port: int = 6334
    use_grpc: bool = True  # gRPC is faster for vector batch ops
    api_key: str | None = None  # Optional; enable Qdrant API key auth in prod


class PostgresSettings(BaseModel):
    """PostgreSQL connection and connection-pool settings."""

    dsn: PostgresDsn  # Full async DSN, e.g. postgresql+asyncpg://...
    pool_size: int = 20
    max_overflow: int = 10
    pool_timeout: int = 30  # seconds to wait for a connection from pool
    pool_recycle: int = 1800  # recycle connections every 30 min


class RedisSettings(BaseModel):
    """Redis connection and cache TTL settings."""

    url: str = "redis://localhost:6379/0"
    query_cache_ttl: int = 300  # 5 minutes for query result cache
    embedding_cache_ttl: int = 3600  # 1 hour for embedding cache
    max_connections: int = 50


class EmbeddingSettings(BaseModel):
    """Dense + sparse embedding model settings."""

    model_name: str = "BAAI/bge-large-en-v1.5"
    dense_dimension: int = 1024  # Output dimension of the dense encoder
    batch_size: int = 32  # Texts per forward pass
    device: str = "cpu"  # "cuda" for GPU acceleration
    # BGE models use a query prefix for retrieval; leave empty for symmetric models
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    passage_prefix: str = ""
    # Bare-metal: load from pre-downloaded local dir instead of HuggingFace Hub
    # Set via: EMBEDDING__MODEL_CACHE_DIR=./models
    model_cache_dir: str = "./models"


class RerankSettings(BaseModel):
    """Cross-encoder reranker settings."""

    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 64  # Pairs per forward pass
    device: str = "cpu"
    # Bare-metal: load from pre-downloaded local dir instead of HuggingFace Hub
    # Set via: RERANK__MODEL_CACHE_DIR=./models
    model_cache_dir: str = "./models"


class LLMSettings(BaseModel):
    """LLM generation backend settings."""

    provider: LLMProvider = LLMProvider.OPENAI
    base_url: str = "https://api.openai.com/v1"
    api_key: SecretStr  # Required; no default
    model_name: str = "gpt-4o-mini"
    max_tokens: int = 1024
    temperature: float = 0.1
    timeout_seconds: int = 30


class RetrievalSettings(BaseModel):
    """Retrieval pipeline tuning parameters."""

    default_top_k_retrieval: int = 200  # Candidates fetched from Qdrant
    default_top_k_rerank: int = 7  # Candidates returned to the LLM
    score_threshold: float = 0.3  # Minimum fusion score to keep a chunk
    fusion_strategy: FusionStrategy = FusionStrategy.RRF
    rrf_k: int = 60  # RRF constant (higher = smoother)
    # Weighted fusion weights (only used when fusion_strategy=WEIGHTED)
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    enable_query_rewrite: bool = False
    enable_crag: bool = False
    max_retrieval_attempts: int = 2
    grader_model: str | None = None
    grader_threshold: float = 0.5
    rewrite_on_irrelevant: bool = True


class GraphSettings(BaseModel):
    """Property graph retrieval and indexing settings."""

    enabled: bool = False
    backend: Literal["neo4j", "simple"] = "neo4j"
    neo4j_url: str = "bolt://neo4j:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    graph_vector_collection_name: str = "rag_graph_nodes"
    extraction_model: str | None = None
    timeout_seconds: int = 60
    max_triplets_per_chunk: int = 10


class ChunkingSettings(BaseModel):
    """Text chunking parameters for the ingestion pipeline."""

    target_tokens: int = 512  # Ideal chunk size in tiktoken tokens
    min_tokens: int = 100  # Chunks smaller than this are merged
    max_tokens: int = 800  # Hard ceiling; larger chunks are split
    overlap_tokens: int = 100  # Sliding window overlap


class JWTSettings(BaseModel):
    """JWT authentication settings."""

    secret_key: SecretStr  # Required; generate with `openssl rand -hex 32`
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    issuer: str | None = None


class RateLimitSettings(BaseModel):
    """Per-tenant rate limiting (P2)."""

    enabled: bool = False
    requests_per_minute: int = 60
    burst_size: int = 10


class OpenWebUISettings(BaseModel):
    """OpenWebUI integration settings."""

    enabled: bool = True
    default_tenant_id: str = "default"
    service_key: SecretStr = SecretStr("")


# ---------------------------------------------------------------------------
# Root Settings
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Root application settings — all values loaded from environment / .env.

    Nested values use ``__`` as delimiter:
        QDRANT__HOST=qdrant
        POSTGRES__DSN=postgresql+asyncpg://user:pass@host:5432/ragdb
        LLM__API_KEY=sk-...
        JWT__SECRET_KEY=<hex>
    """

    app_name: str = "RAG System"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    # --- Required nested settings (no defaults for their required fields) ---
    qdrant: QdrantSettings = QdrantSettings()
    postgres: PostgresSettings = Field(
        default_factory=lambda: PostgresSettings(
            dsn=cast(PostgresDsn, "postgresql+asyncpg://user:pass@localhost:5432/rag")
        )
    )
    redis: RedisSettings = RedisSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    rerank: RerankSettings = RerankSettings()
    llm: LLMSettings = Field(default_factory=lambda: LLMSettings(api_key=SecretStr("test-key")))
    retrieval: RetrievalSettings = RetrievalSettings()
    graph: GraphSettings = GraphSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    jwt: JWTSettings = Field(
        default_factory=lambda: JWTSettings(secret_key=SecretStr("test-secret-key"))
    )
    rate_limit: RateLimitSettings = RateLimitSettings()
    openwebui: OpenWebUISettings = OpenWebUISettings()

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",  # QDRANT__HOST → qdrant.host
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",  # Tolerate unknown env vars
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance.

    Use this in FastAPI dependencies:
        from app.core.config import get_settings
        settings: Settings = Depends(get_settings)
    """
    return Settings()
