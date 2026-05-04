"""
Rerank Service.

Implements ``BaseReranker`` using ``sentence-transformers`` CrossEncoder.
Default model: cross-encoder/ms-marco-MiniLM-L-6-v2

CPU-bound inference is offloaded to a dedicated ``ThreadPoolExecutor`` to
avoid blocking the async event loop.  A 15-second asyncio timeout is applied.

For GPU: set ``settings.rerank.device = "cuda"``.

Production extension point: wrap in a separate process with a
``multiprocessing.Queue`` for true isolation of model memory.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sentence_transformers import CrossEncoder
import structlog

from app.core.config import Settings
from app.core.exceptions import RerankError
from app.interfaces.reranker import BaseReranker
from app.models.domain import RetrievedChunk


log = structlog.get_logger(__name__)

RERANK_TIMEOUT: float = 15.0  # seconds
_SIGMOID_SCALE: float = 1.0  # applied before scipy sigmoid


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    return float(1.0 / (1.0 + np.exp(-x)))


class RerankService(BaseReranker):
    """Cross-encoder reranker.

    Runs ``CrossEncoder.predict()`` synchronously on a dedicated thread pool
    (``max_workers=2``) to prevent monopolising the shared default executor.
    Sigmoid is applied to raw logits to produce scores in [0, 1].
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._rerank_settings = settings.rerank

        # Dedicated thread pool — keeps reranker from starving other executors
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reranker")

        log.info("reranker_model_loading", model=self._rerank_settings.model_name)
        self._model = CrossEncoder(
            self._rerank_settings.model_name,
            device=self._rerank_settings.device,
            # Do NOT pass activation_fn here; we apply sigmoid manually
            # so callers get raw logit values from _score_batch.
        )
        log.info("reranker_model_loaded", model=self._rerank_settings.model_name)

    # ------------------------------------------------------------------
    # BaseReranker implementation
    # ------------------------------------------------------------------

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score candidates with cross-encoder and return the top_k.

        Steps:
        1. Build (query, content) pairs.
        2. Run ``CrossEncoder.predict()`` on a thread pool executor.
        3. Apply sigmoid to raw logits.
        4. Sort by score descending; take top_k.
        5. Populate ``rerank_score`` on each returned chunk.

        Does NOT mutate the original ``candidates`` list.

        Args:
            query: Raw user query string.
            candidates: Retrieval-stage candidates (may be a large list ~200).
            top_k: Number of top-scored candidates to return.

        Returns:
            New list of top ``top_k`` chunks sorted by rerank_score descending.

        Raises:
            RerankError: On model inference failure.
            RerankError: Wraps asyncio.TimeoutError on 15-second timeout breach.
        """
        _log = log.bind(
            service="RerankService",
            method="rerank",
            candidate_count=len(candidates),
            top_k=top_k,
        )
        _log.info("rerank_start")

        if not candidates:
            _log.info("rerank_empty_candidates")
            return []

        try:
            pairs = [(query, chunk.chunk.content) for chunk in candidates]

            loop = asyncio.get_event_loop()
            raw_scores: list[float] = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._score_batch, pairs),
                timeout=RERANK_TIMEOUT,
            )

            # Apply sigmoid to convert raw logits → [0, 1]
            sigmoid_scores = [_sigmoid(s) for s in raw_scores]

            # Sort candidates by score descending (do not mutate original)
            scored = sorted(
                zip(candidates, sigmoid_scores, strict=True),
                key=lambda x: x[1],
                reverse=True,
            )

            # Build result: copy chunks with rerank_score populated
            result: list[RetrievedChunk] = []
            for chunk, score in scored[:top_k]:
                ranked = RetrievedChunk(
                    chunk=chunk.chunk,
                    dense_score=chunk.dense_score,
                    sparse_score=chunk.sparse_score,
                    fusion_score=chunk.fusion_score,
                    rerank_score=score,
                )
                result.append(ranked)

            _log.info("rerank_success", returned=len(result))
            return result

        except TimeoutError:
            _log.error("rerank_timeout", timeout=RERANK_TIMEOUT)
            raise RerankError(f"Reranker timed out after {RERANK_TIMEOUT}s") from None
        except RerankError:
            raise
        except Exception as exc:
            _log.error("rerank_error", error=str(exc))
            raise RerankError(f"Cross-encoder reranking failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Synchronous inference (called via run_in_executor)
    # ------------------------------------------------------------------

    def _score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Synchronous batch scoring.  Called via ``loop.run_in_executor()``.

        Uses ``CrossEncoder.predict()`` which returns raw float logits.
        Sigmoid is NOT applied here — the caller does that.

        Args:
            pairs: List of (query, passage) tuples.

        Returns:
            Raw float logits (one per pair).
        """
        raw = self._model.predict(
            pairs,
            batch_size=self._rerank_settings.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return raw.tolist()  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Verify the cross-encoder model is loaded and responsive.

        Runs a dummy predict in the executor to confirm the thread pool
        and model are functional.

        Returns:
            True if inference succeeds; False otherwise.
        """
        try:
            loop = asyncio.get_event_loop()
            await asyncio.wait_for(
                loop.run_in_executor(
                    self._executor,
                    self._score_batch,
                    [("health check query", "health check passage")],
                ),
                timeout=RERANK_TIMEOUT,
            )
            return True
        except Exception as exc:
            log.warning("reranker_health_check_failed", error=str(exc))
            return False

    async def close(self) -> None:
        """Shut down the thread pool executor gracefully."""
        self._executor.shutdown(wait=False)
        log.info("reranker_executor_shutdown")


# --- Extension Points ---
# 1. Replace with Cohere Rerank API: implement ``CohereRerankService(BaseReranker)``
#    that calls ``cohere.AsyncClient.rerank()`` with the candidate texts.
#    No thread pool needed — the API call is async I/O.
# 2. Replace with a larger cross-encoder: change ``model_name`` in settings to
#    ``cross-encoder/ms-marco-MiniLM-L-12-v2`` or ``BAAI/bge-reranker-large``.
# 3. Separate process isolation: replace ``ThreadPoolExecutor`` with a
#    ``multiprocessing.Queue`` pattern where the model lives in a worker process,
#    eliminating GIL contention and isolating OOM crashes.
# 4. GPU batching: set ``device="cuda"`` and increase ``batch_size`` in settings
#    to exploit GPU parallelism (typical speedup: 10–50× over CPU).
