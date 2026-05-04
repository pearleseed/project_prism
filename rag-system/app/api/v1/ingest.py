"""Ingestion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.core.exceptions import PermissionError
from app.dependencies import get_current_user, get_ingestion_service, require_role
from app.models.api_schemas import IngestResponseSchema
from app.models.db_models import UserORM
from app.models.enums import ChunkingStrategy, UserRole
from app.services.ingestion import IngestionService


router = APIRouter(prefix="/ingest", tags=["Ingestion"])

_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


@router.post(
    "",
    response_model=IngestResponseSchema,
    status_code=202,
)
async def ingest_document(
    file: UploadFile = File(...),
    tenant_id: str = Form(...),
    document_type: str = Form(default="general"),
    chunking_strategy: ChunkingStrategy = Form(default=ChunkingStrategy.DOCLING_NATIVE),
    current_user: UserORM = Depends(get_current_user),
    _role: None = Depends(require_role(UserRole.ADMIN, UserRole.EDITOR)),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponseSchema:
    """Upload and ingest a document for the current tenant."""
    if tenant_id != current_user.tenant_id:
        raise PermissionError("Cannot ingest documents for another tenant")

    file_bytes = await file.read()
    if len(file_bytes) > _MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")

    metadata = {
        "document_type": document_type,
        "original_filename": file.filename or "unknown",
    }

    return await ingestion_service.ingest(
        file_bytes=file_bytes,
        file_name=file.filename or "unnamed",
        tenant_id=current_user.tenant_id,
        metadata=metadata,
        chunking_strategy=chunking_strategy,
    )
