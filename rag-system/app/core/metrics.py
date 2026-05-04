"""
Prometheus metrics definitions (P1).

All metrics are registered at module import time. Concrete service
implementations call the ``record_*`` helpers to increment counters and
observe histograms. The ``/metrics`` endpoint is added by the
``prometheus-fastapi-instrumentator`` in ``app/main.py``.

This module is intentionally thin — it only defines the metric objects and
provides helper functions. Business logic lives in the services.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram


# ---------------------------------------------------------------------------
# Request counters
# ---------------------------------------------------------------------------

QUERY_REQUESTS_TOTAL = Counter(
    "rag_query_requests_total",
    "Total number of RAG query requests",
    ["tenant_id", "retrieval_mode", "status"],
)

INGEST_REQUESTS_TOTAL = Counter(
    "rag_ingest_requests_total",
    "Total number of document ingestion requests",
    ["tenant_id", "status"],
)

# ---------------------------------------------------------------------------
# Latency histograms (seconds)
# ---------------------------------------------------------------------------

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

EMBEDDING_LATENCY = Histogram(
    "rag_embedding_duration_seconds",
    "Time spent generating query embeddings",
    ["batch_size"],
    buckets=_LATENCY_BUCKETS,
)

RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds",
    "Time spent on Qdrant hybrid search",
    ["retrieval_mode"],
    buckets=_LATENCY_BUCKETS,
)

RERANK_LATENCY = Histogram(
    "rag_rerank_duration_seconds",
    "Time spent on cross-encoder reranking",
    ["candidate_count"],
    buckets=_LATENCY_BUCKETS,
)

LLM_LATENCY = Histogram(
    "rag_llm_duration_seconds",
    "Time spent on LLM generation (first token to last)",
    ["provider", "model"],
    buckets=_LATENCY_BUCKETS,
)

TOTAL_QUERY_LATENCY = Histogram(
    "rag_total_query_duration_seconds",
    "End-to-end RAG query latency (from request received to response sent)",
    ["tenant_id"],
    buckets=_LATENCY_BUCKETS,
)

# ---------------------------------------------------------------------------
# Gauges
# ---------------------------------------------------------------------------

CACHE_HIT_RATIO = Gauge(
    "rag_cache_hit_ratio",
    "Rolling ratio of cache hits to total query requests",
)

ACTIVE_INGESTION_JOBS = Gauge(
    "rag_active_ingestion_jobs",
    "Number of documents currently being processed by the ingestion pipeline",
)

# ---------------------------------------------------------------------------
# Error counters
# ---------------------------------------------------------------------------

RETRIEVAL_ERRORS_TOTAL = Counter(
    "rag_retrieval_errors_total",
    "Number of retrieval stage errors",
    ["error_type"],
)

LLM_ERRORS_TOTAL = Counter(
    "rag_llm_errors_total",
    "Number of LLM generation errors",
    ["provider", "error_type"],
)

AGENTIC_WORKFLOW_EVENTS_TOTAL = Counter(
    "rag_agentic_workflow_events_total",
    "Agentic workflow events and decisions",
    ["event", "label"],
)
