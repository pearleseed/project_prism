"""OpenAI-compatible adapter endpoints for OpenWebUI and compatible clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import time
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import AuthError
from app.core.security import decode_access_token, verify_service_key
from app.dependencies import get_pipeline, get_settings
from app.models.api_schemas import QueryRequestSchema
from app.models.domain import RAGResponse
from app.models.enums import RetrievalMode
from app.services.pipeline import AgenticRAGWorkflow


router = APIRouter(prefix="", tags=["OpenAI Compatible"])
_PIPELINE_DEP = Depends(get_pipeline)
_SETTINGS_DEP = Depends(get_settings)

_MODEL_CATALOG: dict[str, tuple[RetrievalMode, str]] = {
    "rag-hybrid": (
        RetrievalMode.HYBRID,
        "RAG System - Hybrid retrieval with reranking",
    ),
    "rag-dense": (
        RetrievalMode.DENSE,
        "RAG System - Dense-only retrieval",
    ),
    "rag-sparse": (
        RetrievalMode.SPARSE,
        "RAG System - Sparse-only retrieval",
    ),
}


class OpenAIChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]]


class OpenAIChatRequest(BaseModel):
    model: str = "rag-hybrid"
    messages: list[OpenAIChatMessage]
    stream: bool = False
    temperature: float = 0.1
    top_p: float | None = None
    max_tokens: int | None = 1024
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    logit_bias: dict[str, float] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.get("/v1/models")
async def list_models() -> dict[str, Any]:
    """Return discoverable adapter models in OpenAI-compatible shape."""
    created = int(time.time())
    data = [
        {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "rag",
            "permission": [],
            "root": model_id,
            "description": description,
        }
        for model_id, (_, description) in _MODEL_CATALOG.items()
    ]
    return {"object": "list", "data": data}


@router.post("/v1/chat/completions")
async def chat_completions(
    request: OpenAIChatRequest,
    authorization: str = Header(default=""),
    pipeline: AgenticRAGWorkflow = _PIPELINE_DEP,
    settings: Settings = _SETTINGS_DEP,
):
    """Translate OpenAI chat requests into internal RAG pipeline calls."""
    query = _extract_query_from_messages(request.messages)
    tenant_id = _extract_tenant_id(request, authorization, settings)
    user_id = _extract_user_id(request, authorization, settings)
    conversation_id = _extract_conversation_id(request)
    retrieval_mode = _model_to_retrieval_mode(request.model)

    top_k = _extract_top_k(request.metadata)
    filters = _extract_filters(request.metadata)
    history_context = _build_history_context(request.messages)

    query_request = QueryRequestSchema(
        query=query,
        tenant_id=tenant_id,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        filters=filters,
        stream=request.stream,
    )

    if request.stream:
        stream = _stream_openai_format(
            pipeline=pipeline,
            query_request=query_request,
            model=request.model,
            user_id=user_id,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            history_context=history_context,
        )
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    rag_response = await pipeline.query(
        query_request,
        user_id=user_id,
        tenant_id=tenant_id,
        conversation_id=conversation_id,
        history_context=history_context,
    )
    return JSONResponse(content=_build_openai_response(rag_response, request.model))


def _extract_query_from_messages(messages: list[OpenAIChatMessage]) -> str:
    for message in reversed(messages):
        if message.role != "user":
            continue
        text = _content_to_text(message.content)
        if text:
            return text

    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="No user message found in request.messages",
    )


def _extract_tenant_id(request: OpenAIChatRequest, authorization: str, settings: Settings) -> str:
    metadata_tenant = str(request.metadata.get("tenant_id", "")).strip()
    service_tenant = verify_service_key(authorization, settings)
    if service_tenant:
        return metadata_tenant or service_tenant

    claims = _decode_jwt_claims(authorization, settings)
    jwt_tenant = str(claims.get("tenant_id", "")).strip()
    if jwt_tenant:
        if metadata_tenant and metadata_tenant != jwt_tenant:
            raise AuthError("Cross-tenant access is not allowed")
        return metadata_tenant or jwt_tenant

    raise AuthError("Authentication required for /v1/chat/completions")


def _extract_user_id(request: OpenAIChatRequest, authorization: str, settings: Settings) -> str:
    metadata_user = str(request.metadata.get("user_id", "")).strip()
    if metadata_user:
        return metadata_user

    if verify_service_key(authorization, settings):
        return "openwebui-service"

    claims = _decode_jwt_claims(authorization, settings)
    jwt_user = str(claims.get("sub", "")).strip()
    if jwt_user:
        return jwt_user

    raise AuthError("Authentication required for /v1/chat/completions")


def _extract_conversation_id(request: OpenAIChatRequest) -> str | None:
    conversation_id = str(
        request.metadata.get("conversation_id") or request.metadata.get("chat_id") or ""
    ).strip()
    return conversation_id or None


def _model_to_retrieval_mode(model_id: str) -> RetrievalMode:
    model_key = model_id.strip().lower()
    model_entry = _MODEL_CATALOG.get(model_key)
    if model_entry is None:
        for separator in ("/", ":", "."):
            if separator in model_key:
                model_entry = _MODEL_CATALOG.get(model_key.rsplit(separator, 1)[-1])
                if model_entry is not None:
                    break
    if model_entry is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported model: {model_id}",
        )
    return model_entry[0]


def _build_openai_response(rag_response: RAGResponse, model: str) -> dict[str, Any]:
    completion_tokens = rag_response.tokens_used
    if completion_tokens <= 0:
        completion_tokens = max(1, len(rag_response.answer.split()))

    prompt_tokens = max(1, completion_tokens * 2)

    return {
        "id": f"chatcmpl-{rag_response.query_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": rag_response.answer,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "citations": _build_citations(rag_response),
    }


async def _stream_openai_format(
    *,
    pipeline: AgenticRAGWorkflow,
    query_request: QueryRequestSchema,
    model: str,
    user_id: str,
    tenant_id: str,
    conversation_id: str | None,
    history_context: str | None,
) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())

    yield _sse_chunk(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"delta": {"role": "assistant"}, "index": 0}],
        }
    )

    async for raw_event in pipeline.query_stream(
        query_request,
        user_id=user_id,
        tenant_id=tenant_id,
        conversation_id=conversation_id,
        history_context=history_context,
    ):
        payload = _parse_sse_payload(raw_event)
        if payload is None:
            continue

        token = payload.get("token")
        if isinstance(token, str) and token:
            yield _sse_chunk(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"delta": {"content": token}, "index": 0}],
                }
            )

        if payload.get("event") == "done":
            yield _sse_chunk(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
                }
            )
            yield "data: [DONE]\n\n"
            return

    yield _sse_chunk(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
        }
    )
    yield "data: [DONE]\n\n"


def _decode_jwt_claims(authorization: str, settings: Settings) -> dict[str, Any]:
    header = authorization.strip()
    if not header.startswith("Bearer "):
        return {}

    token = header.removeprefix("Bearer ").strip()
    if not token:
        return {}

    try:
        return decode_access_token(token, settings)
    except Exception:
        return {}


def _extract_top_k(metadata: dict[str, Any]) -> int:
    try:
        value = int(metadata.get("top_k", 7))
    except (TypeError, ValueError):
        value = 7
    return max(1, min(20, value))


def _extract_filters(metadata: dict[str, Any]) -> dict[str, Any]:
    filters = metadata.get("filters", {})
    if isinstance(filters, dict):
        return filters
    return {}


def _build_history_context(messages: list[OpenAIChatMessage]) -> str | None:
    last_user_idx = -1
    for idx, message in enumerate(messages):
        if message.role == "user" and _content_to_text(message.content):
            last_user_idx = idx

    if last_user_idx < 0:
        return None

    history_lines: list[str] = []
    for idx, message in enumerate(messages):
        if idx == last_user_idx:
            continue

        text = _content_to_text(message.content)
        if not text:
            continue

        one_line = " ".join(text.split())
        if len(one_line) > 280:
            one_line = f"{one_line[:277]}..."
        history_lines.append(f"{message.role}: {one_line}")

    if not history_lines:
        return None

    return "\n".join(history_lines[-8:])


def _content_to_text(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue

        text = ""
        item_type = str(item.get("type", ""))
        if item_type in {"text", "input_text"}:
            text = str(item.get("text") or item.get("content") or "")
        elif isinstance(item.get("text"), str):
            text = str(item.get("text", ""))
        elif isinstance(item.get("content"), str):
            text = str(item.get("content", ""))

        if text.strip():
            parts.append(text.strip())

    return "\n".join(parts).strip()


def _build_citations(response: RAGResponse) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for source in response.sources:
        metadata = dict(source.chunk.metadata)
        source_name = (
            str(
                metadata.get("file_name")
                or metadata.get("source_name")
                or metadata.get("title")
                or ""
            ).strip()
            or source.chunk.document_id
        )
        score = source.rerank_score if source.rerank_score is not None else source.fusion_score

        citations.append(
            {
                "source": {
                    "name": source_name,
                    "url": metadata.get("url"),
                },
                "document": [source.chunk.content],
                "metadata": [
                    {
                        **metadata,
                        "chunk_id": source.chunk.chunk_id,
                        "score": score,
                    }
                ],
            }
        )
    return citations


def _parse_sse_payload(raw_event: str) -> dict[str, Any] | None:
    line = raw_event.strip()
    if not line.startswith("data: "):
        return None

    payload = line[len("data: ") :].strip()
    if not payload:
        return None

    if payload == "[DONE]":
        return {"event": "done"}

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None

    if isinstance(data, dict):
        return data
    return None


def _sse_chunk(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
