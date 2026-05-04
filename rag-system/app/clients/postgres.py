"""
PostgreSQL async engine and session factory.

Uses ``SQLAlchemy 2.0`` async engine backed by ``asyncpg``.
Provides:
  - ``create_async_pg_engine()`` — build the async engine from settings
  - ``create_session_factory()`` — ``async_sessionmaker`` instance
  - ``get_session()`` — async context manager for a single DB session
  - ``check_connection()`` — health check coroutine
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine as sa_create_async_engine,
)
import structlog

from app.core.config import PostgresSettings
from app.core.exceptions import DatabaseError


log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------


def create_async_pg_engine(settings: PostgresSettings) -> AsyncEngine:
    """Build a SQLAlchemy async engine from ``PostgresSettings``.

    The engine uses ``asyncpg`` under the hood.  Connection pool parameters
    are read directly from settings.

    Args:
        settings: The ``PostgresSettings`` section from the root ``Settings``.

    Returns:
        A configured ``AsyncEngine`` ready for session creation.
    """
    engine = sa_create_async_engine(
        str(settings.dsn),
        echo=False,
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        pool_timeout=settings.pool_timeout,
        pool_recycle=settings.pool_recycle,
        pool_pre_ping=True,  # Recycle stale connections automatically
    )
    log.info(
        "postgres_engine_created",
        dsn=str(settings.dsn).split("@")[-1],  # Log host/db, not credentials
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
    )
    return engine


def create_async_engine(settings: PostgresSettings) -> AsyncEngine:
    """Backward-compatible alias required by the Phase 2 plan."""
    return create_async_pg_engine(settings)


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an ``async_sessionmaker`` bound to *engine*.

    Each session is configured with:
    - ``expire_on_commit=False`` — safe for async contexts (avoids lazy loads
      after commit that would require a live connection).
    - ``autoflush=False`` — manual flush control for explicit transaction handling.

    Args:
        engine: The async engine returned by ``create_async_pg_engine()``.

    Returns:
        A callable session factory.  Call it (no arguments) to get a new session.
    """
    return async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


# ---------------------------------------------------------------------------
# Session context manager
# ---------------------------------------------------------------------------


@asynccontextmanager
async def get_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """Async context manager that yields a transactional session.

    Commits on success; rolls back on any exception.  The session is always
    closed when the block exits.

    Usage::

        async with get_session(session_factory) as session:
            result = await session.execute(select(UserORM))

    Raises:
        DatabaseError: Wraps SQLAlchemy errors that escape the block.
    """
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except SQLAlchemyError as exc:
            await session.rollback()
            log.error("db_session_error", error=str(exc))
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


async def check_connection(engine: AsyncEngine) -> bool:
    """Verify the database is reachable by executing a lightweight query.

    Returns:
        True if the engine can connect and execute ``SELECT 1``; False otherwise.
    """
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        log.warning("postgres_health_check_failed", error=str(exc))
        return False


# --- Extension Points ---
# 1. Read-replica support: create a second engine pointing at the replica URL
#    and expose a ``get_read_session()`` context manager that uses it.
# 2. Statement-level timeouts: pass ``connect_args={"command_timeout": 5}`` to
#    ``create_async_engine`` to enforce per-statement limits via asyncpg.
# 3. PgBouncer / transaction pooling: set ``pool_size=1, max_overflow=0`` and
#    let PgBouncer manage the actual pool; update ``pool_pre_ping`` as needed.
# 4. Multi-tenancy row-level security: set ``SET app.tenant_id = ...`` via
#    ``conn.execute(text(...))`` inside the session context manager.
