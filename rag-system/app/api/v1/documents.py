"""Document registry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path, Query, Response, status

from app.dependencies import (
    get_current_user,
    get_metadata_service,
    get_retrieval_service,
    require_role,
)
from app.models.api_schemas import DocumentListSchema, DocumentSchema
from app.models.db_models import DocumentORM, UserORM
from app.models.enums import DocumentStatus, UserRole
from app.services.metadata import MetadataService
from app.services.retrieval import RetrievalService


router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("", response_model=DocumentListSchema, summary="List documents")
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: UserORM = Depends(get_current_user),
    metadata_service: MetadataService = Depends(get_metadata_service),
) -> DocumentListSchema:
    offset = (page - 1) * page_size
    docs = await metadata_service.list_documents(
        tenant_id=current_user.tenant_id,
        limit=page_size,
        offset=offset,
    )
    total = await metadata_service.count_documents(current_user.tenant_id)

    return DocumentListSchema(
        items=[_to_document_schema(doc) for doc in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{document_id}", response_model=DocumentSchema, summary="Get document")
async def get_document(
    document_id: str = Path(..., description="Document UUID"),
    current_user: UserORM = Depends(get_current_user),
    metadata_service: MetadataService = Depends(get_metadata_service),
) -> DocumentSchema:
    doc = await metadata_service.get_document(document_id, current_user.tenant_id)
    return _to_document_schema(doc)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete document",
)
async def delete_document(
    document_id: str = Path(..., description="Document UUID"),
    current_user: UserORM = Depends(get_current_user),
    _role: None = Depends(require_role(UserRole.ADMIN, UserRole.EDITOR)),
    metadata_service: MetadataService = Depends(get_metadata_service),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> Response:
    await retrieval_service.delete_document(document_id, current_user.tenant_id)
    await metadata_service.delete_document(document_id, current_user.tenant_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _to_document_schema(doc: DocumentORM) -> DocumentSchema:
    return DocumentSchema(
        id=doc.id,
        tenant_id=doc.tenant_id,
        file_name=doc.file_name,
        file_hash=doc.file_hash,
        status=DocumentStatus(doc.status),
        chunk_count=doc.chunk_count,
        metadata=doc.metadata_ or {},
        created_at=doc.created_at.isoformat(),
        indexed_at=doc.indexed_at.isoformat() if doc.indexed_at else None,
    )
