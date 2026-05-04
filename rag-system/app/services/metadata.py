"""
Metadata Service.

All PostgreSQL operations for documents, users, tenants, and query logs.
Uses SQLAlchemy 2.0 async sessions via ``async_sessionmaker``.

All methods are transactional: commit on success, rollback on error.
Multi-tenancy is enforced at the service layer — every query filters by
``tenant_id`` to prevent cross-tenant data access.

``log_query()`` is non-blocking best-effort: exceptions are logged and
suppressed, never propagated to callers.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
import structlog

from app.core.exceptions import (
    DatabaseError,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from app.models.db_models import (
    ConversationORM,
    ConversationTurnORM,
    DocumentORM,
    QueryLogORM,
    TenantORM,
    UserORM,
)
from app.models.domain import QueryRequest, RAGResponse
from app.models.enums import DocumentStatus


log = structlog.get_logger(__name__)


class MetadataService:
    """All PostgreSQL CRUD operations for the RAG system.

    Injected via FastAPI ``Depends()``.  The ``session_factory`` is the
    ``async_sessionmaker`` created by ``create_session_factory()`` in
    ``app/clients/postgres.py``.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    async def create_document(
        self,
        tenant_id: str,
        file_name: str,
        file_hash: str,
        metadata: dict,
    ) -> DocumentORM:
        """Create a new document record.

        Checks for duplicate ``file_hash`` within the same tenant before
        inserting.  This prevents re-ingesting identical files.

        Args:
            tenant_id: Owning tenant UUID.
            file_name: Original file name (for display purposes).
            file_hash: SHA-256 hex digest of the file content.
            metadata: Arbitrary user-supplied metadata dict.

        Returns:
            The newly created ``DocumentORM`` instance (id assigned).

        Raises:
            DuplicateDocumentError: If a document with the same hash already
                exists for this tenant.
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(service="MetadataService", method="create_document", tenant_id=tenant_id)
        _log.info("create_document_start")
        async with self._session_factory() as session:
            try:
                # Duplicate check (within tenant)
                existing = await session.scalar(
                    select(DocumentORM).where(
                        DocumentORM.tenant_id == tenant_id,
                        DocumentORM.file_hash == file_hash,
                    )
                )
                if existing is not None:
                    raise DuplicateDocumentError(
                        f"Document with hash {file_hash!r} already exists "
                        f"for tenant {tenant_id!r} (id={existing.id})"
                    )

                doc = DocumentORM(
                    tenant_id=tenant_id,
                    file_name=file_name,
                    file_hash=file_hash,
                    status=DocumentStatus.PENDING.value,
                    metadata_=metadata,
                )
                session.add(doc)
                await session.commit()
                await session.refresh(doc)
                _log.info("create_document_success", document_id=doc.id)
                return doc
            except DuplicateDocumentError:
                await session.rollback()
                raise
            except IntegrityError as exc:
                await session.rollback()
                _log.error("create_document_integrity_error", error=str(exc))
                raise DuplicateDocumentError(
                    f"Duplicate document detected (integrity constraint): {exc}"
                ) from exc
            except SQLAlchemyError as exc:
                await session.rollback()
                _log.error("create_document_db_error", error=str(exc))
                raise DatabaseError(f"Failed to create document: {exc}") from exc

    async def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        chunk_count: int | None = None,
    ) -> None:
        """Update a document's processing status (and optionally chunk count).

        Args:
            document_id: UUID of the document to update.
            status: New ``DocumentStatus`` value.
            chunk_count: Set when transitioning to INDEXED status.

        Raises:
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(
            service="MetadataService",
            method="update_document_status",
            document_id=document_id,
            status=status,
        )
        _log.info("update_status_start")
        async with self._session_factory() as session:
            try:
                doc = await session.get(DocumentORM, document_id)
                if doc is None:
                    raise DocumentNotFoundError(f"Document {document_id!r} not found")
                doc.status = status.value
                if chunk_count is not None:
                    doc.chunk_count = chunk_count
                await session.commit()
                _log.info("update_status_success")
            except DocumentNotFoundError:
                await session.rollback()
                raise
            except SQLAlchemyError as exc:
                await session.rollback()
                _log.error("update_status_db_error", error=str(exc))
                raise DatabaseError(f"Failed to update document status: {exc}") from exc

    async def get_document(self, document_id: str, tenant_id: str) -> DocumentORM:
        """Fetch a document by ID, scoped to ``tenant_id``.

        Multi-tenancy safety: the ``tenant_id`` filter prevents a tenant from
        accessing another tenant's document even if they know the UUID.

        Args:
            document_id: UUID of the document.
            tenant_id: Must match the document's tenant.

        Returns:
            The ``DocumentORM`` instance.

        Raises:
            DocumentNotFoundError: If not found or tenant mismatch.
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(
            service="MetadataService",
            method="get_document",
            document_id=document_id,
            tenant_id=tenant_id,
        )
        _log.info("get_document_start")
        async with self._session_factory() as session:
            try:
                doc = await session.scalar(
                    select(DocumentORM).where(
                        DocumentORM.id == document_id,
                        DocumentORM.tenant_id == tenant_id,
                    )
                )
                if doc is None:
                    raise DocumentNotFoundError(
                        f"Document {document_id!r} not found for tenant {tenant_id!r}"
                    )
                _log.info("get_document_success")
                return doc
            except DocumentNotFoundError:
                raise
            except SQLAlchemyError as exc:
                _log.error("get_document_db_error", error=str(exc))
                raise DatabaseError(f"Failed to fetch document: {exc}") from exc

    async def get_document_by_hash(self, tenant_id: str, file_hash: str) -> DocumentORM | None:
        """Return a document by content hash within a tenant, if it exists."""
        _log = log.bind(
            service="MetadataService",
            method="get_document_by_hash",
            tenant_id=tenant_id,
        )
        _log.info("get_document_by_hash_start")
        async with self._session_factory() as session:
            try:
                doc = await session.scalar(
                    select(DocumentORM).where(
                        DocumentORM.tenant_id == tenant_id,
                        DocumentORM.file_hash == file_hash,
                    )
                )
                _log.info("get_document_by_hash_success", found=doc is not None)
                return doc
            except SQLAlchemyError as exc:
                _log.error("get_document_by_hash_db_error", error=str(exc))
                raise DatabaseError(f"Failed to fetch document by hash: {exc}") from exc

    async def list_documents(
        self,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentORM]:
        """List documents for a tenant with pagination.

        Args:
            tenant_id: Tenant to list documents for.
            limit: Maximum number of results (default 50).
            offset: Pagination offset.

        Returns:
            List of ``DocumentORM`` instances ordered by ``created_at`` desc.

        Raises:
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(
            service="MetadataService",
            method="list_documents",
            tenant_id=tenant_id,
            limit=limit,
            offset=offset,
        )
        _log.info("list_documents_start")
        async with self._session_factory() as session:
            try:
                result = await session.scalars(
                    select(DocumentORM)
                    .where(DocumentORM.tenant_id == tenant_id)
                    .order_by(DocumentORM.created_at.desc())
                    .limit(limit)
                    .offset(offset)
                )
                docs = list(result.all())
                _log.info("list_documents_success", count=len(docs))
                return docs
            except SQLAlchemyError as exc:
                _log.error("list_documents_db_error", error=str(exc))
                raise DatabaseError(f"Failed to list documents: {exc}") from exc

    async def count_documents(self, tenant_id: str) -> int:
        """Return total document count for the tenant."""
        _log = log.bind(
            service="MetadataService",
            method="count_documents",
            tenant_id=tenant_id,
        )
        _log.info("count_documents_start")
        async with self._session_factory() as session:
            try:
                count = await session.scalar(
                    select(func.count())
                    .select_from(DocumentORM)
                    .where(DocumentORM.tenant_id == tenant_id)
                )
                total = int(count or 0)
                _log.info("count_documents_success", total=total)
                return total
            except SQLAlchemyError as exc:
                _log.error("count_documents_db_error", error=str(exc))
                raise DatabaseError(f"Failed to count documents: {exc}") from exc

    async def delete_document(self, document_id: str, tenant_id: str) -> None:
        """Soft-delete a document by setting status to FAILED.

        Note: A real soft-delete would add a ``deleted_at`` column.  Since the
        current ``DocumentORM`` doesn't have one, we mark the status as FAILED
        and note the intent here as an extension point.

        Args:
            document_id: UUID of the document to delete.
            tenant_id: Owning tenant (enforces multi-tenancy).

        Raises:
            DocumentNotFoundError: If the document doesn't exist for this tenant.
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(
            service="MetadataService",
            method="delete_document",
            document_id=document_id,
            tenant_id=tenant_id,
        )
        _log.info("delete_document_start")
        async with self._session_factory() as session:
            try:
                doc = await session.scalar(
                    select(DocumentORM).where(
                        DocumentORM.id == document_id,
                        DocumentORM.tenant_id == tenant_id,
                    )
                )
                if doc is None:
                    raise DocumentNotFoundError(
                        f"Document {document_id!r} not found for tenant {tenant_id!r}"
                    )
                # Soft-delete: mark status as FAILED
                # Extension point: add deleted_at = func.now() when the column exists
                doc.status = DocumentStatus.FAILED.value
                await session.commit()
                _log.info("delete_document_success")
            except DocumentNotFoundError:
                await session.rollback()
                raise
            except SQLAlchemyError as exc:
                await session.rollback()
                _log.error("delete_document_db_error", error=str(exc))
                raise DatabaseError(f"Failed to delete document: {exc}") from exc

    # ------------------------------------------------------------------
    # Query log
    # ------------------------------------------------------------------

    async def log_query(
        self,
        query_request: QueryRequest,
        response: RAGResponse,
    ) -> None:
        """Persist a ``QueryLogORM`` entry for auditing and analytics.

        Non-blocking best-effort: any exception is logged but NOT propagated.
        Callers are guaranteed this method will not raise.

        Args:
            query_request: The original query context.
            response: The final RAG response including sources and latency.
        """
        try:
            retrieved_ids = [rc.chunk.chunk_id for rc in response.sources]
            # reranked_ids = same in this context (sources are already reranked)
            reranked_ids = [
                rc.chunk.chunk_id for rc in response.sources if rc.rerank_score is not None
            ]

            async with self._session_factory() as session:
                entry = QueryLogORM(
                    tenant_id=query_request.tenant_id,
                    user_id=query_request.user_id,
                    raw_query=query_request.raw_query,
                    retrieved_chunk_ids=retrieved_ids,
                    reranked_chunk_ids=reranked_ids,
                    latency_ms=response.total_latency_ms,
                    token_count=response.tokens_used,
                )
                session.add(entry)
                await session.commit()
                log.info(
                    "query_logged",
                    query_id=query_request.query_id,
                    tenant_id=query_request.tenant_id,
                )
        except Exception as exc:
            log.error(
                "query_log_failed",
                query_id=query_request.query_id,
                error=str(exc),
            )
            # Intentionally do not re-raise

    # ------------------------------------------------------------------
    # User operations
    # ------------------------------------------------------------------

    async def get_user_by_email(self, email: str, tenant_id: str) -> UserORM | None:
        """Retrieve a user by email, scoped to the tenant.

        Args:
            email: User email address.
            tenant_id: Owning tenant UUID.

        Returns:
            ``UserORM`` instance if found, else ``None``.

        Raises:
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(
            service="MetadataService",
            method="get_user_by_email",
            tenant_id=tenant_id,
        )
        _log.info("get_user_start")
        async with self._session_factory() as session:
            try:
                user = await session.scalar(
                    select(UserORM).where(
                        UserORM.email == email,
                        UserORM.tenant_id == tenant_id,
                        UserORM.is_active.is_(True),
                    )
                )
                _log.info("get_user_success", found=user is not None)
                return user
            except SQLAlchemyError as exc:
                _log.error("get_user_db_error", error=str(exc))
                raise DatabaseError(f"Failed to fetch user: {exc}") from exc

    async def get_user_by_id(self, user_id: str, tenant_id: str) -> UserORM | None:
        """Retrieve an active user by user_id within the tenant."""
        _log = log.bind(
            service="MetadataService",
            method="get_user_by_id",
            tenant_id=tenant_id,
            user_id=user_id,
        )
        _log.info("get_user_by_id_start")
        async with self._session_factory() as session:
            try:
                user = await session.scalar(
                    select(UserORM).where(
                        UserORM.id == user_id,
                        UserORM.tenant_id == tenant_id,
                        UserORM.is_active.is_(True),
                    )
                )
                _log.info("get_user_by_id_success", found=user is not None)
                return user
            except SQLAlchemyError as exc:
                _log.error("get_user_by_id_db_error", error=str(exc))
                raise DatabaseError(f"Failed to fetch user by id: {exc}") from exc

    # ------------------------------------------------------------------
    # Tenant operations
    # ------------------------------------------------------------------

    async def verify_tenant(self, tenant_id: str) -> bool:
        """Check if a tenant exists and is active.

        Args:
            tenant_id: Tenant UUID to verify.

        Returns:
            True if the tenant exists and is active; False otherwise.

        Raises:
            DatabaseError: On unexpected database failure.
        """
        _log = log.bind(service="MetadataService", method="verify_tenant", tenant_id=tenant_id)
        _log.info("verify_tenant_start")
        async with self._session_factory() as session:
            try:
                tenant = await session.scalar(
                    select(TenantORM).where(
                        TenantORM.id == tenant_id,
                        TenantORM.is_active.is_(True),
                    )
                )
                result = tenant is not None
                _log.info("verify_tenant_success", active=result)
                return result
            except SQLAlchemyError as exc:
                _log.error("verify_tenant_db_error", error=str(exc))
                raise DatabaseError(f"Failed to verify tenant: {exc}") from exc

    # ------------------------------------------------------------------
    # Conversation operations
    # ------------------------------------------------------------------

    async def get_recent_conversation_turns(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        limit: int = 10,
    ) -> list[ConversationTurnORM]:
        """Return the most recent turns for a tenant-scoped conversation."""
        _log = log.bind(
            service="MetadataService",
            method="get_recent_conversation_turns",
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            limit=limit,
        )
        _log.info("get_recent_conversation_turns_start")
        async with self._session_factory() as session:
            try:
                rows = await session.scalars(
                    select(ConversationTurnORM)
                    .join(
                        ConversationORM,
                        ConversationTurnORM.conversation_id == ConversationORM.id,
                    )
                    .where(
                        ConversationORM.id == conversation_id,
                        ConversationORM.tenant_id == tenant_id,
                        ConversationORM.user_id == user_id,
                    )
                    .order_by(ConversationTurnORM.created_at.desc())
                    .limit(max(1, min(limit, 50)))
                )
                turns = list(rows.all())
                turns.reverse()
                _log.info("get_recent_conversation_turns_success", count=len(turns))
                return turns
            except SQLAlchemyError as exc:
                _log.error("get_recent_conversation_turns_db_error", error=str(exc))
                raise DatabaseError(f"Failed to fetch conversation turns: {exc}") from exc

    async def append_conversation_turns(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        query_log_id: str | None = None,
        title: str | None = None,
    ) -> None:
        """Create/update a conversation and append user + assistant turns."""
        _log = log.bind(
            service="MetadataService",
            method="append_conversation_turns",
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )
        _log.info("append_conversation_turns_start")
        async with self._session_factory() as session:
            try:
                conversation = await session.scalar(
                    select(ConversationORM).where(
                        ConversationORM.id == conversation_id,
                        ConversationORM.tenant_id == tenant_id,
                        ConversationORM.user_id == user_id,
                    )
                )
                if conversation is None:
                    conversation = ConversationORM(
                        id=conversation_id,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        title=(title or user_message[:120]).strip() or None,
                    )
                    session.add(conversation)
                else:
                    conversation.updated_at = func.now()
                    if not conversation.title and title:
                        conversation.title = title

                if user_message.strip():
                    session.add(
                        ConversationTurnORM(
                            id=str(uuid4()),
                            conversation_id=conversation_id,
                            role="user",
                            content=user_message.strip(),
                            query_log_id=query_log_id,
                        )
                    )
                if assistant_message.strip():
                    session.add(
                        ConversationTurnORM(
                            id=str(uuid4()),
                            conversation_id=conversation_id,
                            role="assistant",
                            content=assistant_message.strip(),
                            query_log_id=query_log_id,
                        )
                    )

                await session.commit()
                _log.info("append_conversation_turns_success")
            except SQLAlchemyError as exc:
                await session.rollback()
                _log.error("append_conversation_turns_db_error", error=str(exc))
                raise DatabaseError(f"Failed to append conversation turns: {exc}") from exc


# --- Extension Points ---
# 1. Add ``deleted_at`` column to ``DocumentORM`` and update ``delete_document``
#    to set it via ``func.now()``.  Add a ``soft_delete`` flag to all queries.
# 2. Add Redis caching for ``get_document`` / ``verify_tenant`` with a short TTL
#    (e.g. 30s) to reduce PostgreSQL load on hot paths.
# 3. Implement ``bulk_create_documents()`` for batch ingestion pipelines using
#    ``session.execute(insert(DocumentORM).values([...]))`` with ON CONFLICT DO NOTHING.
# 4. Add ``get_document_stats(tenant_id)`` returning aggregate counts by status
#    for the admin dashboard using SQLAlchemy ``func.count()`` GROUP BY.
