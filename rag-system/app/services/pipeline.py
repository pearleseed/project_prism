"""Agentic RAG workflow orchestration service."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
import hashlib
import json
import time
from typing import Any, cast
from uuid import uuid4

from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
import structlog

from app.core.config import Settings
from app.core.exceptions import CacheError, PermissionError, TenantNotFoundError
from app.interfaces.cache import BaseCache
from app.interfaces.embedder import BaseEmbedder
from app.interfaces.llm_client import BaseLLMClient
from app.interfaces.reranker import BaseReranker
from app.interfaces.retriever import BaseRetriever
from app.models.api_schemas import QueryRequestSchema
from app.models.domain import QueryRequest, RAGResponse, RetrievedChunk, TextChunk
from app.services.llm import SYSTEM_PROMPT, build_context_block
from app.services.metadata import MetadataService


logger = structlog.get_logger(__name__)

_QUERY_REWRITE_SYSTEM_PROMPT = (
    "You rewrite search queries for retrieval. Return only the rewritten query with no commentary."
)

_QUERY_REWRITE_USER_PROMPT = (
    "Rewrite this search query to be more specific and retrieval-friendly.\n"
    "Return only the rewritten query, nothing else.\n"
    "Original query: {query}"
)

_CRAG_GRADER_SYSTEM_PROMPT = (
    "You are a retrieval relevance grader. Return strict JSON only, with keys "
    '"relevant" (boolean) and "reason" (short string).'
)

_CRAG_GRADER_USER_PROMPT = (
    "Question:\n{query}\n\n"
    "Retrieved context:\n{context}\n\n"
    "Can the context answer the question? Return JSON only."
)

_NO_DOCS_ANSWER = (
    "I could not find sufficient information in the provided documents to answer this question."
)


class QueryStartEvent(StartEvent):
    request: QueryRequestSchema
    user_id: str
    tenant_id: str
    conversation_id: str | None = None
    history_context: str | None = None
    stream: bool = False


class CacheLookupEvent(Event):
    pass


class RewriteEvent(Event):
    query: str
    attempt: int = 0
    reason: str | None = None


class RetrieveEvent(Event):
    query: str
    attempt: int = 0


class EvaluateEvent(Event):
    query: str
    attempt: int
    candidates: list[RetrievedChunk]


class GraphRetrieveEvent(Event):
    query: str
    candidates: list[RetrievedChunk]


class FuseEvent(Event):
    query: str
    vector_candidates: list[RetrievedChunk]
    graph_candidates: list[RetrievedChunk]


class RerankEvent(Event):
    query: str
    candidates: list[RetrievedChunk]


class GenerateEvent(Event):
    query: str
    sources: list[RetrievedChunk]


class QueryStreamEvent(Event):
    payload: dict[str, Any]


class AgenticRAGWorkflow(Workflow):
    """Event-driven Agentic RAG query workflow.

    The HTTP layer calls ``query`` and ``query_stream`` directly, but the
    internal work is modeled as LlamaIndex Workflow steps so CRAG loops and
    graph retrieval can branch without growing a procedural pipeline.
    """

    def __init__(
        self,
        embedding_service: BaseEmbedder,
        retrieval_service: BaseRetriever,
        rerank_service: BaseReranker,
        llm_service: BaseLLMClient,
        metadata_service: MetadataService,
        cache: BaseCache,
        settings: Settings,
        graph_service: Any | None = None,
    ) -> None:
        super().__init__(
            timeout=float(settings.llm.timeout_seconds + 30),
            disable_validation=True,
            workflow_name="AgenticRAGWorkflow",
        )
        self._embedding_service = embedding_service
        self._retrieval_service = retrieval_service
        self._rerank_service = rerank_service
        self._llm_service = llm_service
        self._metadata_service = metadata_service
        self._cache = cache
        self._settings = settings
        self._graph_service = graph_service

    async def query(
        self,
        request: QueryRequestSchema,
        user_id: str,
        tenant_id: str,
        conversation_id: str | None = None,
        history_context: str | None = None,
    ) -> RAGResponse:
        """Run the workflow and return the final RAG response."""
        start_event = QueryStartEvent(
            request=request.model_copy(update={"stream": False}),
            user_id=user_id,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            history_context=history_context,
            stream=False,
        )
        result = await self.run(start_event=start_event)
        if not isinstance(result, RAGResponse):
            raise TypeError(f"Workflow returned unexpected result: {type(result)!r}")
        return result

    async def query_stream(
        self,
        request: QueryRequestSchema,
        user_id: str,
        tenant_id: str,
        conversation_id: str | None = None,
        history_context: str | None = None,
    ) -> AsyncIterator[str]:
        """Run the workflow and yield SSE-formatted events."""
        start_event = QueryStartEvent(
            request=request.model_copy(update={"stream": True}),
            user_id=user_id,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            history_context=history_context,
            stream=True,
        )
        handler = self.run(start_event=start_event)
        async for event in handler.stream_events():
            if isinstance(event, QueryStreamEvent):
                yield self._sse(event.payload)
        await handler
        yield "data: [DONE]\n\n"

    @step
    async def prepare_query(self, ctx: Context, ev: QueryStartEvent) -> CacheLookupEvent:
        if ev.request.tenant_id != ev.tenant_id:
            raise PermissionError("Cannot query across tenants")

        query_id = str(uuid4())
        total_start = time.perf_counter()
        log = logger.bind(query_id=query_id, tenant_id=ev.tenant_id, user_id=ev.user_id)

        if not await self._metadata_service.verify_tenant(ev.tenant_id):
            raise TenantNotFoundError(f"Tenant {ev.tenant_id!r} does not exist or is inactive")

        effective_conversation_id = ev.conversation_id or ev.request.conversation_id
        conversation_context = await self._resolve_conversation_context(
            conversation_id=effective_conversation_id,
            tenant_id=ev.tenant_id,
            user_id=ev.user_id,
            history_context=ev.history_context,
        )
        query_request = self._build_query_request(
            query_id=query_id,
            request=ev.request,
            tenant_id=ev.tenant_id,
            user_id=ev.user_id,
            conversation_id=effective_conversation_id,
            conversation_context=conversation_context,
        )
        cache_key = self._cache_key(
            ev.request.query,
            ev.request.filters,
            ev.tenant_id,
            ev.request.top_k,
            effective_conversation_id,
            conversation_context,
        )

        await ctx.store.set("query_id", query_id)
        await ctx.store.set("query_request", query_request)
        await ctx.store.set("cache_key", cache_key)
        await ctx.store.set("stream", ev.stream)
        await ctx.store.set("total_start", total_start)
        await ctx.store.set("latency_breakdown", {})
        await ctx.store.set("log", log)
        log.info("agentic_workflow_start", stream=ev.stream)
        return CacheLookupEvent()

    @step
    async def lookup_cache(self, ctx: Context, ev: CacheLookupEvent) -> RewriteEvent | StopEvent:
        del ev
        cache_key = await ctx.store.get("cache_key")
        cached = await self._cache_get(str(cache_key))
        if cached is None:
            query_request = await self._get_query_request(ctx)
            return RewriteEvent(query=query_request.raw_query, attempt=0)

        query_request = await self._get_query_request(ctx)
        log = await ctx.store.get("log")
        if log is not None:
            log.info("agentic_workflow_cache_hit", cache_hit=True)
        self._background_persist_conversation(query_request, cached)
        if await ctx.store.get("stream", False):
            ctx.write_event_to_stream(QueryStreamEvent(payload={"token": cached.answer}))
            ctx.write_event_to_stream(
                QueryStreamEvent(
                    payload={
                        "event": "done",
                        "query_id": cached.query_id,
                        "sources": self._to_source_summaries(cached.sources),
                        "total_latency_ms": cached.total_latency_ms,
                    }
                )
            )
        return StopEvent(result=cached)

    @step
    async def rewrite_query(self, ctx: Context, ev: RewriteEvent) -> RetrieveEvent:
        query_request = await self._get_query_request(ctx)
        should_rewrite = ev.attempt > 0 or self._settings.retrieval.enable_query_rewrite
        if not should_rewrite:
            return RetrieveEvent(query=ev.query, attempt=ev.attempt)

        log = await ctx.store.get("log")
        rewritten = await self._maybe_rewrite_query(ev.query, log)
        if rewritten:
            query_request.transformed_query = rewritten
            await ctx.store.set("query_request", query_request)
            if log is not None:
                log.info(
                    "agentic_query_rewritten",
                    attempt=ev.attempt,
                    reason=ev.reason,
                    rewritten_query=rewritten,
                )
            return RetrieveEvent(query=rewritten, attempt=ev.attempt)
        return RetrieveEvent(query=ev.query, attempt=ev.attempt)

    @step
    async def retrieve_candidates(self, ctx: Context, ev: RetrieveEvent) -> EvaluateEvent:
        query_request = await self._get_query_request(ctx)
        query_request.transformed_query = ev.query if ev.query != query_request.raw_query else None
        await ctx.store.set("query_request", query_request)

        emb_start = time.perf_counter()
        dense_vector, sparse_vector = await self._embed_query(ev.query)
        await self._record_latency(ctx, "embedding_ms", emb_start)

        retrieval_start = time.perf_counter()
        candidates = await self._retrieval_service.search(
            query_request, dense_vector, sparse_vector
        )
        await self._record_latency(ctx, "retrieval_ms", retrieval_start)
        self._record_counter("retrieval_attempt", query_request.retrieval_mode.value)
        return EvaluateEvent(query=ev.query, attempt=ev.attempt, candidates=candidates)

    @step
    async def evaluate_retrieval(
        self, ctx: Context, ev: EvaluateEvent
    ) -> RewriteEvent | GraphRetrieveEvent | StopEvent:
        query_request = await self._get_query_request(ctx)
        max_attempts = max(1, self._settings.retrieval.max_retrieval_attempts)
        can_retry = ev.attempt + 1 < max_attempts
        log = await ctx.store.get("log")

        if not ev.candidates:
            if self._settings.retrieval.enable_crag and can_retry:
                self._record_counter("crag_retry", "empty")
                return RewriteEvent(
                    query=ev.query,
                    attempt=ev.attempt + 1,
                    reason="empty_retrieval",
                )
            response = await self._build_early_response(
                query_id=query_request.query_id,
                reason="no documents found",
                ctx=ctx,
            )
            self._background_finalize(query_request, response)
            if await ctx.store.get("stream", False):
                self._write_done_stream(ctx, response, include_answer_token=True)
            return StopEvent(result=response)

        if not self._settings.retrieval.enable_crag:
            return GraphRetrieveEvent(query=ev.query, candidates=ev.candidates)

        grade_start = time.perf_counter()
        relevant, reason = await self._grade_candidates(ev.query, ev.candidates)
        await self._record_latency(ctx, "grade_ms", grade_start)
        self._record_counter("grader_decision", "relevant" if relevant else "irrelevant")
        if log is not None:
            log.info("agentic_retrieval_graded", relevant=relevant, reason=reason)

        if not relevant and can_retry and self._settings.retrieval.rewrite_on_irrelevant:
            return RewriteEvent(query=ev.query, attempt=ev.attempt + 1, reason=reason)

        return GraphRetrieveEvent(query=ev.query, candidates=ev.candidates)

    @step
    async def retrieve_graph_context(self, ctx: Context, ev: GraphRetrieveEvent) -> FuseEvent:
        graph_candidates: list[RetrievedChunk] = []
        graph_service = self._graph_service
        if self._graph_enabled() and graph_service is not None:
            graph_start = time.perf_counter()
            try:
                query_request = await self._get_query_request(ctx)
                graph_candidates = await graph_service.retrieve(query_request, ev.query)
                self._record_counter("graph_hits", str(bool(graph_candidates)).lower())
            except Exception as exc:  # pragma: no cover - backend-specific
                log = await ctx.store.get("log")
                if log is not None:
                    log.warning("agentic_graph_retrieval_failed", error=str(exc))
                self._record_counter("graph_failures", type(exc).__name__)
            finally:
                await self._record_latency(ctx, "graph_retrieval_ms", graph_start)

        return FuseEvent(
            query=ev.query,
            vector_candidates=ev.candidates,
            graph_candidates=graph_candidates,
        )

    @step
    async def fuse_candidates(self, ctx: Context, ev: FuseEvent) -> RerankEvent:
        del ctx
        fused = self._fuse_sources(ev.vector_candidates, ev.graph_candidates)
        return RerankEvent(query=ev.query, candidates=fused)

    @step
    async def rerank_candidates(self, ctx: Context, ev: RerankEvent) -> GenerateEvent | StopEvent:
        query_request = await self._get_query_request(ctx)
        if not ev.candidates:
            response = await self._build_early_response(
                query_id=query_request.query_id,
                reason="no documents found",
                ctx=ctx,
            )
            self._background_finalize(query_request, response)
            if await ctx.store.get("stream", False):
                self._write_done_stream(ctx, response, include_answer_token=True)
            return StopEvent(result=response)

        rerank_start = time.perf_counter()
        reranked = await self._rerank_service.rerank(
            ev.query,
            ev.candidates,
            top_k=query_request.top_k_rerank,
        )
        await self._record_latency(ctx, "rerank_ms", rerank_start)
        return GenerateEvent(query=ev.query, sources=reranked)

    @step
    async def generate_answer(self, ctx: Context, ev: GenerateEvent) -> StopEvent:
        query_request = await self._get_query_request(ctx)
        context = build_context_block(ev.sources)
        llm_query = self._build_llm_query(
            query_request.raw_query,
            query_request.conversation_context,
        )
        llm_start = time.perf_counter()

        if await ctx.store.get("stream", False):
            chunks: list[str] = []
            async for token in self._llm_service.generate_stream(
                SYSTEM_PROMPT,
                context,
                llm_query,
                max_tokens=self._settings.llm.max_tokens,
            ):
                chunks.append(token)
                ctx.write_event_to_stream(QueryStreamEvent(payload={"token": token}))
            answer = "".join(chunks)
        else:
            answer = await self._llm_service.generate(
                SYSTEM_PROMPT,
                context,
                llm_query,
                max_tokens=self._settings.llm.max_tokens,
                temperature=self._settings.llm.temperature,
            )

        await self._record_latency(ctx, "llm_ms", llm_start)
        response = RAGResponse(
            query_id=query_request.query_id,
            answer=answer,
            sources=ev.sources,
            latency_breakdown=await ctx.store.get("latency_breakdown", {}),
            total_latency_ms=self._measure(await ctx.store.get("total_start")),
            model_used=self._settings.llm.model_name,
            tokens_used=0,
        )
        self._background_finalize(query_request, response)
        if await ctx.store.get("stream", False):
            self._write_done_stream(ctx, response, include_answer_token=False)
        return StopEvent(result=response)

    async def _get_query_request(self, ctx: Context) -> QueryRequest:
        value = await ctx.store.get("query_request")
        if not isinstance(value, QueryRequest):
            raise TypeError("Workflow query_request state is missing or invalid")
        return value

    async def _record_latency(self, ctx: Context, key: str, start_time: float) -> None:
        latency_breakdown = await ctx.store.get("latency_breakdown", {})
        latency_breakdown[key] = self._measure(start_time)
        await ctx.store.set("latency_breakdown", latency_breakdown)

    @staticmethod
    def _measure(start_time: float) -> float:
        """Return elapsed milliseconds since *start_time*."""
        return (time.perf_counter() - start_time) * 1000

    async def _build_early_response(self, query_id: str, reason: str, ctx: Context) -> RAGResponse:
        return RAGResponse(
            query_id=query_id,
            answer=_NO_DOCS_ANSWER if reason == "no documents found" else reason,
            sources=[],
            latency_breakdown=await ctx.store.get("latency_breakdown", {}),
            total_latency_ms=self._measure(await ctx.store.get("total_start")),
            model_used=self._settings.llm.model_name,
            tokens_used=0,
        )

    def _build_query_request(
        self,
        query_id: str,
        request: QueryRequestSchema,
        tenant_id: str,
        user_id: str,
        conversation_id: str | None = None,
        conversation_context: str | None = None,
    ) -> QueryRequest:
        return QueryRequest(
            query_id=query_id,
            tenant_id=tenant_id,
            user_id=user_id,
            raw_query=request.query,
            transformed_query=None,
            conversation_id=conversation_id,
            conversation_context=conversation_context,
            top_k_retrieval=self._settings.retrieval.default_top_k_retrieval,
            top_k_rerank=request.top_k,
            retrieval_mode=request.retrieval_mode,
            filters=request.filters,
            score_threshold=self._settings.retrieval.score_threshold,
        )

    @staticmethod
    def _cache_key(
        raw_query: str,
        filters: dict,
        tenant_id: str,
        top_k: int,
        conversation_id: str | None = None,
        conversation_context: str | None = None,
    ) -> str:
        filters_json = json.dumps(filters, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            (
                f"agentic:v1:{raw_query}{filters_json}{top_k}"
                f"{conversation_id or ''}{conversation_context or ''}"
            ).encode()
        ).hexdigest()
        return f"query:{tenant_id}:{digest}"

    async def _cache_get(self, cache_key: str) -> RAGResponse | None:
        try:
            cached_raw = await self._cache.get(cache_key)
        except CacheError as exc:
            logger.warning("pipeline_cache_get_failed", error=str(exc))
            return None

        if cached_raw is None:
            return None

        try:
            payload = json.loads(cached_raw)
            return self._deserialize_response(payload)
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning("pipeline_cache_deserialize_failed", error=str(exc))
            return None

    async def _embed_query(self, query: str) -> tuple[list[float], dict[int, float]]:
        embed_query = getattr(self._embedding_service, "embed_query", None)
        if callable(embed_query):
            embed_query_call = cast(
                Callable[[str], Awaitable[tuple[list[float], dict[int, float]]]],
                embed_query,
            )
            dense, sparse = await embed_query_call(query)
            return dense, sparse

        dense_list, sparse_list = await asyncio.gather(
            self._embedding_service.embed_dense([query]),
            self._embedding_service.embed_sparse([query]),
        )
        return dense_list[0], sparse_list[0]

    def _background_finalize(self, request: QueryRequest, response: RAGResponse) -> None:
        self._background_log_query(request, response)
        self._background_cache_set(self._cache_key_for_request(request), response)
        self._background_persist_conversation(request, response)

    def _cache_key_for_request(self, request: QueryRequest) -> str:
        return self._cache_key(
            request.raw_query,
            request.filters,
            request.tenant_id,
            request.top_k_rerank,
            request.conversation_id,
            request.conversation_context,
        )

    def _background_log_query(self, request: QueryRequest, response: RAGResponse) -> None:
        async def _run() -> None:
            try:
                await self._metadata_service.log_query(request, response)
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("pipeline_background_log_failed", error=str(exc))

        asyncio.create_task(_run())

    def _background_cache_set(self, cache_key: str, response: RAGResponse) -> None:
        async def _run() -> None:
            try:
                await self._cache.set(
                    cache_key,
                    json.dumps(self._serialize_response(response)),
                    self._settings.redis.query_cache_ttl,
                )
            except CacheError as exc:
                logger.warning("pipeline_cache_set_failed", error=str(exc))

        asyncio.create_task(_run())

    def _background_persist_conversation(
        self, request: QueryRequest, response: RAGResponse
    ) -> None:
        conversation_id = request.conversation_id
        if not conversation_id:
            return

        persist = getattr(self._metadata_service, "append_conversation_turns", None)
        if not callable(persist):
            return
        persist_call = cast(Callable[..., Awaitable[None]], persist)

        async def _run() -> None:
            try:
                await persist_call(
                    conversation_id=conversation_id,
                    tenant_id=request.tenant_id,
                    user_id=request.user_id,
                    user_message=request.raw_query,
                    assistant_message=response.answer,
                    query_log_id=response.query_id,
                    title=self._conversation_title(request.raw_query),
                )
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("pipeline_background_persist_conversation_failed", error=str(exc))

        asyncio.create_task(_run())

    async def _resolve_conversation_context(
        self,
        conversation_id: str | None,
        tenant_id: str,
        user_id: str,
        history_context: str | None,
    ) -> str | None:
        sections: list[str] = []

        if history_context and history_context.strip():
            sections.append(f"Recent chat history:\n{history_context.strip()}")

        if conversation_id:
            fetch_turns = getattr(self._metadata_service, "get_recent_conversation_turns", None)
            if callable(fetch_turns):
                fetch_turns_call = cast(Callable[..., Awaitable[list[object]]], fetch_turns)
                try:
                    turns = await fetch_turns_call(
                        conversation_id=conversation_id,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        limit=10,
                    )
                    summary = self._summarize_turns(turns)
                    if summary:
                        sections.append(f"Persisted conversation summary:\n{summary}")
                except Exception as exc:  # pragma: no cover - best effort
                    logger.warning("pipeline_load_conversation_context_failed", error=str(exc))

        if not sections:
            return None
        return "\n\n".join(sections)

    @staticmethod
    def _summarize_turns(turns: list[object]) -> str:
        lines: list[str] = []
        for turn in turns[-8:]:
            role = str(getattr(turn, "role", "user")).strip().lower() or "user"
            content = " ".join(str(getattr(turn, "content", "")).split())
            if not content:
                continue
            if len(content) > 240:
                content = f"{content[:237]}..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _conversation_title(raw_query: str) -> str:
        compact = " ".join(raw_query.split())
        return compact[:120]

    @staticmethod
    def _build_llm_query(raw_query: str, conversation_context: str | None) -> str:
        if not conversation_context:
            return raw_query
        return f"Conversation context:\n{conversation_context}\n\nCurrent question:\n{raw_query}"

    async def _maybe_rewrite_query(
        self,
        query: str,
        log: structlog.stdlib.BoundLogger | None,
    ) -> str | None:
        try:
            rewritten = await self._llm_service.generate(
                _QUERY_REWRITE_SYSTEM_PROMPT,
                "",
                _QUERY_REWRITE_USER_PROMPT.format(query=query),
                max_tokens=128,
                temperature=0.0,
            )
        except Exception as exc:
            if log is not None:
                log.warning("query_rewrite_failed", error=str(exc))
            return None

        cleaned = rewritten.strip()
        if not cleaned:
            return None
        return cleaned

    async def _grade_candidates(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> tuple[bool, str]:
        context = build_context_block(candidates[: min(5, len(candidates))])
        raw = await self._llm_service.generate(
            _CRAG_GRADER_SYSTEM_PROMPT,
            "",
            _CRAG_GRADER_USER_PROMPT.format(query=query, context=context),
            max_tokens=128,
            temperature=0.0,
        )
        return self._parse_grade(raw)

    @staticmethod
    def _parse_grade(raw: str) -> tuple[bool, str]:
        normalized = raw.strip()
        try:
            payload = json.loads(normalized)
            relevant = bool(payload.get("relevant"))
            reason = str(payload.get("reason", "")).strip() or "grader_json"
            return relevant, reason
        except (ValueError, TypeError, AttributeError):
            lowered = normalized.lower()
            if lowered.startswith("yes") or '"relevant": true' in lowered:
                return True, "grader_yes"
            if lowered.startswith("no") or '"relevant": false' in lowered:
                return False, "grader_no"
            return True, "grader_unparseable"

    def _graph_enabled(self) -> bool:
        graph_settings = getattr(self._settings, "graph", None)
        return bool(
            graph_settings is not None
            and getattr(graph_settings, "enabled", False)
            and self._graph_service is not None
        )

    @staticmethod
    def _fuse_sources(
        vector_candidates: list[RetrievedChunk],
        graph_candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        by_chunk: dict[str, RetrievedChunk] = {}
        tagged_candidates = [
            *[("vector", item) for item in vector_candidates],
            *[("graph", item) for item in graph_candidates],
        ]
        for source, candidate in tagged_candidates:
            chunk_id = candidate.chunk.chunk_id
            enriched = AgenticRAGWorkflow._with_retrieval_source(candidate, source)
            existing = by_chunk.get(chunk_id)
            if existing is None or enriched.fusion_score > existing.fusion_score:
                by_chunk[chunk_id] = enriched
            else:
                existing_sources = existing.chunk.metadata.get("retrieval_sources", [])
                if source not in existing_sources:
                    existing.chunk.metadata["retrieval_sources"] = [*existing_sources, source]
        return sorted(by_chunk.values(), key=lambda item: item.fusion_score, reverse=True)

    @staticmethod
    def _with_retrieval_source(candidate: RetrievedChunk, source: str) -> RetrievedChunk:
        metadata = dict(candidate.chunk.metadata)
        sources = list(metadata.get("retrieval_sources", []))
        if source not in sources:
            sources.append(source)
        metadata["retrieval_sources"] = sources
        chunk = replace(candidate.chunk, metadata=metadata)
        return replace(candidate, chunk=chunk)

    @staticmethod
    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def _write_done_stream(
        self,
        ctx: Context,
        response: RAGResponse,
        *,
        include_answer_token: bool,
    ) -> None:
        if include_answer_token:
            ctx.write_event_to_stream(QueryStreamEvent(payload={"token": response.answer}))
        ctx.write_event_to_stream(
            QueryStreamEvent(
                payload={
                    "event": "done",
                    "query_id": response.query_id,
                    "sources": self._to_source_summaries(response.sources),
                    "total_latency_ms": response.total_latency_ms,
                }
            )
        )

    @staticmethod
    def _to_source_summaries(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": chunk.chunk.chunk_id,
                "document_id": chunk.chunk.document_id,
                "rerank_score": chunk.rerank_score,
                "metadata": chunk.chunk.metadata,
            }
            for chunk in chunks
        ]

    def _serialize_response(self, response: RAGResponse) -> dict[str, Any]:
        return {
            "query_id": response.query_id,
            "answer": response.answer,
            "sources": [self._serialize_chunk(source) for source in response.sources],
            "latency_breakdown": response.latency_breakdown,
            "total_latency_ms": response.total_latency_ms,
            "model_used": response.model_used,
            "tokens_used": response.tokens_used,
        }

    def _deserialize_response(self, payload: dict[str, Any]) -> RAGResponse:
        return RAGResponse(
            query_id=str(payload["query_id"]),
            answer=str(payload["answer"]),
            sources=[self._deserialize_chunk(item) for item in payload.get("sources", [])],
            latency_breakdown={
                k: float(v) for k, v in payload.get("latency_breakdown", {}).items()
            },
            total_latency_ms=float(payload.get("total_latency_ms", 0.0)),
            model_used=str(payload.get("model_used", self._settings.llm.model_name)),
            tokens_used=int(payload.get("tokens_used", 0)),
        )

    @staticmethod
    def _serialize_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
        return {
            "chunk": {
                "chunk_id": chunk.chunk.chunk_id,
                "document_id": chunk.chunk.document_id,
                "tenant_id": chunk.chunk.tenant_id,
                "content": chunk.chunk.content,
                "token_count": chunk.chunk.token_count,
                "chunk_index": chunk.chunk.chunk_index,
                "metadata": chunk.chunk.metadata,
            },
            "dense_score": chunk.dense_score,
            "sparse_score": chunk.sparse_score,
            "fusion_score": chunk.fusion_score,
            "rerank_score": chunk.rerank_score,
        }

    @staticmethod
    def _deserialize_chunk(payload: dict[str, Any]) -> RetrievedChunk:
        chunk_payload = payload["chunk"]
        chunk = TextChunk(
            chunk_id=str(chunk_payload["chunk_id"]),
            document_id=str(chunk_payload["document_id"]),
            tenant_id=str(chunk_payload["tenant_id"]),
            content=str(chunk_payload["content"]),
            token_count=int(chunk_payload["token_count"]),
            chunk_index=int(chunk_payload["chunk_index"]),
            metadata=dict(chunk_payload.get("metadata", {})),
        )
        dense_score = payload.get("dense_score")
        sparse_score = payload.get("sparse_score")
        rerank_score = payload.get("rerank_score")
        return RetrievedChunk(
            chunk=chunk,
            dense_score=float(dense_score) if dense_score is not None else None,
            sparse_score=float(sparse_score) if sparse_score is not None else None,
            fusion_score=float(payload.get("fusion_score", 0.0)),
            rerank_score=float(rerank_score) if rerank_score is not None else None,
        )

    @staticmethod
    def _record_counter(name: str, label: str) -> None:
        try:
            from app.core import metrics

            counter = getattr(metrics, "AGENTIC_WORKFLOW_EVENTS_TOTAL", None)
            if counter is not None:
                counter.labels(event=name, label=label).inc()
        except Exception:  # pragma: no cover - metrics must never break queries
            return
