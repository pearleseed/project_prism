"""Query endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.exceptions import PermissionError
from app.dependencies import get_current_user, get_pipeline
from app.models.api_schemas import QueryRequestSchema, QueryResponseSchema, SourceSchema
from app.models.db_models import UserORM
from app.models.domain import RAGResponse
from app.services.pipeline import AgenticRAGWorkflow


router = APIRouter(prefix="/query", tags=["Query"])


@router.post(
    "",
    response_model=QueryResponseSchema,
    status_code=200,
    summary="Execute a RAG query",
)
async def query(
    request: QueryRequestSchema,
    current_user: UserORM = Depends(get_current_user),
    pipeline: AgenticRAGWorkflow = Depends(get_pipeline),
) -> QueryResponseSchema:
    """Execute a non-streaming RAG query."""
    if request.tenant_id != current_user.tenant_id:
        raise PermissionError("Cannot query across tenants")

    response = await pipeline.query(request, current_user.id, current_user.tenant_id)
    return _to_query_response(response)


@router.post("/stream", summary="Execute a streaming RAG query")
async def query_stream(
    request: QueryRequestSchema,
    current_user: UserORM = Depends(get_current_user),
    pipeline: AgenticRAGWorkflow = Depends(get_pipeline),
) -> StreamingResponse:
    """Execute a streaming RAG query using SSE."""
    if request.tenant_id != current_user.tenant_id:
        raise PermissionError("Cannot query across tenants")

    stream_request = request.model_copy(update={"stream": True})
    return StreamingResponse(
        pipeline.query_stream(stream_request, current_user.id, current_user.tenant_id),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


def _to_query_response(response: RAGResponse) -> QueryResponseSchema:
    sources = [
        SourceSchema(
            chunk_id=source.chunk.chunk_id,
            document_id=source.chunk.document_id,
            content_preview=source.chunk.content[:200],
            rerank_score=source.rerank_score or 0.0,
            metadata=source.chunk.metadata,
        )
        for source in response.sources
    ]
    return QueryResponseSchema(
        query_id=response.query_id,
        answer=response.answer,
        sources=sources,
        total_latency_ms=response.total_latency_ms,
        latency_breakdown=response.latency_breakdown,
    )
