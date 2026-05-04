"""FastAPI application factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import importlib
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.middleware.logging import RequestLoggingMiddleware
from app.api.middleware.rate_limit import RateLimitMiddleware
from app.api.router import api_router, root_router
from app.clients.postgres import create_async_pg_engine, create_session_factory
from app.clients.qdrant import create_qdrant_client, ensure_collection_exists
from app.clients.redis import create_redis_cache
from app.core.config import get_settings
from app.core.exceptions import (
    AuthError,
    ChunkingError,
    DocumentNotFoundError,
    DocumentParseError,
    DuplicateDocumentError,
    IngestionError,
    LLMTimeoutError,
    PermissionError,
    RAGBaseException,
    RetrievalError,
)
from app.core.logging import get_logger, setup_logging
from app.services.embedding import EmbeddingService
from app.services.graph_store import GraphStoreService
from app.services.llm import LLMService
from app.services.metadata import MetadataService
from app.services.rerank import RerankService
from app.services.retrieval import RetrievalService


logger = get_logger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    setup_logging(
        log_level=settings.log_level,
        json_logs=(settings.environment != "development"),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await _startup(app)
        try:
            yield
        finally:
            await _shutdown(app)

    app = FastAPI(
        title="RAG System API",
        version=settings.app_version,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RateLimitMiddleware)

    _register_metrics(app)

    app.include_router(root_router)
    app.include_router(api_router, prefix="/api")

    _register_exception_handlers(app)
    return app


async def _startup(app: FastAPI) -> None:
    settings = get_settings()
    logger.info("startup_begin", environment=settings.environment)

    app.state.redis_cache = create_redis_cache(settings.redis)
    app.state.db_engine = create_async_pg_engine(settings.postgres)
    app.state.db_session_factory = create_session_factory(app.state.db_engine)
    app.state.qdrant_client = create_qdrant_client(settings.qdrant)

    await ensure_collection_exists(
        client=app.state.qdrant_client,
        settings=settings.qdrant,
        dense_dimension=settings.embedding.dense_dimension,
    )

    app.state.embedding_service = EmbeddingService(settings, app.state.redis_cache)
    app.state.retrieval_service = RetrievalService(settings, app.state.qdrant_client)
    app.state.rerank_service = RerankService(settings)
    app.state.llm_service = LLMService(settings)
    app.state.metadata_service = MetadataService(app.state.db_session_factory)
    app.state.graph_service = GraphStoreService(settings) if settings.graph.enabled else None

    if settings.environment == "development":
        await _run_migrations_in_background()

    await _warm_services(app)
    logger.info("startup_complete")


async def _shutdown(app: FastAPI) -> None:
    logger.info("shutdown_begin")
    if hasattr(app.state, "llm_service"):
        await app.state.llm_service.close()
    if hasattr(app.state, "rerank_service"):
        await app.state.rerank_service.close()
    if hasattr(app.state, "embedding_service"):
        await app.state.embedding_service.close()
    if hasattr(app.state, "redis_cache"):
        await app.state.redis_cache.close()
    if hasattr(app.state, "qdrant_client"):
        await app.state.qdrant_client.close()
    if hasattr(app.state, "db_engine"):
        await app.state.db_engine.dispose()
    logger.info("shutdown_complete")


async def _run_migrations_in_background() -> None:
    """Run Alembic upgrades on startup in development mode."""
    root = Path(__file__).resolve().parents[1]
    alembic_ini = root / "alembic.ini"
    if not alembic_ini.exists():
        logger.warning("alembic_ini_missing", path=str(alembic_ini))
        return

    def _upgrade() -> None:
        config = AlembicConfig(str(alembic_ini))
        config.set_main_option("script_location", str(root / "migrations"))
        command.upgrade(config, "head")

    try:
        await asyncio.to_thread(_upgrade)
    except Exception as exc:  # pragma: no cover - environment-specific startup
        logger.warning("migration_startup_failed", error=str(exc))


async def _warm_services(app: FastAPI) -> None:
    """Lightweight dependency health probes at startup."""
    results = {
        "qdrant": await app.state.retrieval_service.health_check(),
        "reranker": await app.state.rerank_service.health_check(),
        "redis": await app.state.redis_cache.health_check(),
    }
    logger.info("dependency_health", **results)


def _register_metrics(app: FastAPI) -> None:
    """Register application and HTTP metrics for Prometheus scraping."""
    importlib.import_module("app.core.metrics")

    Instrumentator().instrument(app).expose(
        app,
        endpoint="/metrics",
        include_in_schema=False,
        should_gzip=True,
    )


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthError)
    async def _handle_auth(_request: Request, exc: AuthError) -> JSONResponse:
        return _error_response(_request, 401, exc)

    @app.exception_handler(PermissionError)
    async def _handle_permission(_request: Request, exc: PermissionError) -> JSONResponse:
        return _error_response(_request, 403, exc)

    @app.exception_handler(DocumentNotFoundError)
    async def _handle_document_not_found(
        _request: Request,
        exc: DocumentNotFoundError,
    ) -> JSONResponse:
        return _error_response(_request, 404, exc)

    @app.exception_handler(DuplicateDocumentError)
    async def _handle_duplicate_document(
        _request: Request,
        exc: DuplicateDocumentError,
    ) -> JSONResponse:
        return _error_response(_request, 409, exc)

    @app.exception_handler(DocumentParseError)
    async def _handle_document_parse(_request: Request, exc: DocumentParseError) -> JSONResponse:
        return _error_response(_request, 400, exc)

    @app.exception_handler(ChunkingError)
    async def _handle_chunking(_request: Request, exc: ChunkingError) -> JSONResponse:
        return _error_response(_request, 400, exc)

    @app.exception_handler(IngestionError)
    async def _handle_ingestion(_request: Request, exc: IngestionError) -> JSONResponse:
        return _error_response(_request, 400, exc)

    @app.exception_handler(LLMTimeoutError)
    async def _handle_timeout(_request: Request, exc: LLMTimeoutError) -> JSONResponse:
        return _error_response(_request, 504, exc)

    @app.exception_handler(RetrievalError)
    async def _handle_retrieval(_request: Request, exc: RetrievalError) -> JSONResponse:
        return _error_response(_request, 502, exc)

    @app.exception_handler(RAGBaseException)
    async def _handle_rag_base(_request: Request, exc: RAGBaseException) -> JSONResponse:
        logger.error("rag_error", error=str(exc), exc_info=True)
        return _error_response(
            _request,
            500,
            Exception("Internal server error"),
            error_name=exc.__class__.__name__,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error", error=str(exc), exc_info=True)
        return _error_response(
            _request,
            500,
            Exception("An unexpected error occurred"),
            error_name="InternalServerError",
        )


def _error_response(
    request: Request,
    status_code: int,
    exc: Exception,
    error_name: str | None = None,
) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or getattr(
        request.state,
        "request_id",
        str(uuid4()),
    )
    return JSONResponse(
        status_code=status_code,
        content={
            "error": error_name or exc.__class__.__name__,
            "message": str(exc),
            "request_id": request_id,
        },
    )


app = create_app()
