"""FastAPI dependencies and service wiring."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import AuthError, PermissionError
from app.core.security import decode_access_token, ensure_role
from app.interfaces.cache import BaseCache
from app.models.db_models import UserORM
from app.models.enums import UserRole
from app.services.embedding import EmbeddingService
from app.services.graph_store import GraphStoreService
from app.services.ingestion import ChunkingService, IngestionService
from app.services.llm import LLMService
from app.services.metadata import MetadataService
from app.services.pipeline import AgenticRAGWorkflow
from app.services.rerank import RerankService
from app.services.retrieval import RetrievalService


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)


class _NullCache(BaseCache):
    """Fallback cache used when Redis is unavailable."""

    async def get(self, key: str) -> str | None:
        return None

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        return None

    async def delete(self, key: str) -> None:
        return None

    async def close(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return singleton application settings."""
    from app.core.config import get_settings as _get_settings

    return _get_settings()


def _app_state_value(request: Request, name: str) -> Any:
    value = getattr(request.app.state, name, None)
    if value is None:
        raise RuntimeError(f"Application state is missing required dependency: {name}")
    return value


async def get_qdrant_client(
    request: Request,
    _settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncQdrantClient:
    """Return singleton Qdrant client from app state."""
    return _app_state_value(request, "qdrant_client")


async def get_db_engine(request: Request) -> AsyncEngine:
    """Return singleton SQLAlchemy async engine from app state."""
    return _app_state_value(request, "db_engine")


async def get_db_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    """Return async session factory from app state."""
    return _app_state_value(request, "db_session_factory")


async def get_db_session(
    session_factory: Annotated[
        async_sessionmaker[AsyncSession],
        Depends(get_db_session_factory),
    ],
) -> AsyncGenerator[AsyncSession, None]:
    """Yield a transaction-scoped async session."""
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_cache(request: Request) -> BaseCache:
    """Return configured cache implementation."""
    cache = getattr(request.app.state, "redis_cache", None)
    if cache is None:
        return _NullCache()
    return cache


async def get_embedding_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[BaseCache, Depends(get_cache)],
) -> EmbeddingService:
    """Return singleton embedding service."""
    service = getattr(request.app.state, "embedding_service", None)
    if service is None:
        service = EmbeddingService(settings, cache)
        request.app.state.embedding_service = service
    return service


async def get_retrieval_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    qdrant_client: Annotated[AsyncQdrantClient, Depends(get_qdrant_client)],
) -> RetrievalService:
    """Return singleton retrieval service."""
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        service = RetrievalService(settings, qdrant_client)
        request.app.state.retrieval_service = service
    return service


async def get_rerank_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> RerankService:
    """Return singleton rerank service."""
    service = getattr(request.app.state, "rerank_service", None)
    if service is None:
        service = RerankService(settings)
        request.app.state.rerank_service = service
    return service


async def get_llm_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> LLMService:
    """Return singleton LLM service."""
    service = getattr(request.app.state, "llm_service", None)
    if service is None:
        service = LLMService(settings)
        request.app.state.llm_service = service
    return service


async def get_metadata_service(
    request: Request,
    session_factory: Annotated[
        async_sessionmaker[AsyncSession],
        Depends(get_db_session_factory),
    ],
) -> MetadataService:
    """Return singleton metadata service."""
    service = getattr(request.app.state, "metadata_service", None)
    if service is None:
        service = MetadataService(session_factory)
        request.app.state.metadata_service = service
    return service


async def get_chunking_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChunkingService:
    """Return singleton chunking service."""
    service = getattr(request.app.state, "chunking_service", None)
    if service is None:
        service = ChunkingService(settings)
        request.app.state.chunking_service = service
    return service


async def get_graph_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> GraphStoreService | None:
    """Return singleton property graph service when enabled."""
    if not settings.graph.enabled:
        return None

    service = getattr(request.app.state, "graph_service", None)
    if service is None:
        service = GraphStoreService(settings)
        request.app.state.graph_service = service
    return service


async def get_ingestion_service(
    request: Request,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    metadata_service: Annotated[MetadataService, Depends(get_metadata_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    chunking_service: Annotated[ChunkingService, Depends(get_chunking_service)],
    graph_service: Annotated[GraphStoreService | None, Depends(get_graph_service)],
) -> IngestionService:
    """Return singleton ingestion service."""
    service = getattr(request.app.state, "ingestion_service", None)
    if service is None:
        service = IngestionService(
            embedding_service=embedding_service,
            retrieval_service=retrieval_service,
            metadata_service=metadata_service,
            settings=settings,
            chunking_service=chunking_service,
            graph_service=graph_service,
        )
        request.app.state.ingestion_service = service
    return service


async def get_pipeline(
    request: Request,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    rerank_service: Annotated[RerankService, Depends(get_rerank_service)],
    llm_service: Annotated[LLMService, Depends(get_llm_service)],
    metadata_service: Annotated[MetadataService, Depends(get_metadata_service)],
    cache: Annotated[BaseCache, Depends(get_cache)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgenticRAGWorkflow:
    """Return singleton RAG pipeline orchestrator."""
    service = getattr(request.app.state, "pipeline_service", None)
    if service is None:
        graph_service = getattr(request.app.state, "graph_service", None)
        if graph_service is None and settings.graph.enabled:
            graph_service = GraphStoreService(settings)
            request.app.state.graph_service = graph_service
        service = AgenticRAGWorkflow(
            embedding_service=embedding_service,
            retrieval_service=retrieval_service,
            rerank_service=rerank_service,
            llm_service=llm_service,
            metadata_service=metadata_service,
            cache=cache,
            settings=settings,
            graph_service=graph_service,
        )
        request.app.state.pipeline_service = service
    return service


async def get_current_user(
    request: Request,
    token: Annotated[str | None, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
    metadata_service: Annotated[MetadataService, Depends(get_metadata_service)],
) -> UserORM:
    """Decode JWT and load active user record."""
    if not token:
        raise AuthError("Missing bearer token")

    payload = decode_access_token(token, settings)
    user_id = str(payload.get("sub", ""))
    tenant_id = str(payload.get("tenant_id", ""))
    role = str(payload.get("role", ""))

    if not user_id or not tenant_id or not role:
        raise AuthError("Malformed token payload")

    user = await metadata_service.get_user_by_id(user_id=user_id, tenant_id=tenant_id)
    if user is None:
        raise AuthError("User not found or inactive")
    if not getattr(user, "is_active", False):
        raise AuthError("User not found or inactive")

    request.state.user = user
    return user


def require_role(*roles: UserRole):
    """Return a dependency that enforces an allowed-role list."""

    async def _dependency(
        current_user: Annotated[UserORM, Depends(get_current_user)],
    ) -> None:
        try:
            ensure_role(current_user.role, roles)
        except PermissionError:
            raise

    return _dependency
