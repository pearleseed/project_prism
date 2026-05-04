"""
LLM Service.

Implements ``BaseLLMClient``.  Works with any OpenAI-compatible backend:
  - OpenAI API
  - vLLM (/v1 endpoint)
  - Ollama (OpenAI-compat mode)
  - LM Studio (OpenAI-compat mode)
  - LiteLLM proxy

Uses ``httpx.AsyncClient`` for all HTTP calls.
Retries 3× with exponential backoff via tenacity.
Handles HTTP 429 Retry-After headers.
Streams SSE responses for real-time token delivery.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
import json
import ssl
import urllib.error
import urllib.request

import httpx
import structlog

from app.core.config import Settings
from app.core.exceptions import LLMError, LLMRateLimitError, LLMTimeoutError
from app.interfaces.llm_client import BaseLLMClient
from app.models.domain import RetrievedChunk


log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Fixed prompt template — callers MUST NOT modify this
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = """\
You are a precise question-answering assistant. Your task is to answer \
the user's question based EXCLUSIVELY on the provided context passages.

Rules you must follow:
1. Answer only using information present in the context. Do not use prior knowledge.
2. If the context does not contain enough information to answer, respond:
   "I could not find sufficient information in the provided documents to answer this question."
3. Cite the source chunk_id inline when referencing specific facts, like: [source: chunk_id].
4. Be concise but complete. Do not repeat yourself.
5. If the question asks for a list, use bullet points.
6. Never speculate or hallucinate facts.\
"""


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block.

    Example output::

        --- Context Passage 1 [chunk_id: abc123] ---
        Transformers should not exceed 85°C continuous operating temperature...
        --- Context Passage 2 [chunk_id: def456] ---
        ...

    Args:
        chunks: Reranked (or retrieved) chunks to include in context.

    Returns:
        Formatted multi-line context string.
    """
    lines: list[str] = []
    for i, rc in enumerate(chunks, start=1):
        lines.append(f"--- Context Passage {i} [chunk_id: {rc.chunk.chunk_id}] ---")
        lines.append(rc.chunk.content)
    return "\n".join(lines)


def build_user_message(context: str, query: str) -> str:
    """Construct the user turn message from context and query.

    Args:
        context: Output of ``build_context_block()``.
        query: Raw user question.

    Returns:
        Formatted user message string.
    """
    return f"Context:\n{context}\n\nQuestion: {query}"


def call_external_llm_api(
    system_prompt: str,
    user_input: str,
    url: str,
    username: str,
    password: str,
    timeout: float = 10.0,
    verify_ssl: bool = True,
    target_field: str = "system_response",
) -> str:
    """Call an external LLM API via an HTTP POST request using only built-in libraries."""
    payload_dict = {"system_prompt": system_prompt, "user_input": user_input}
    data = json.dumps(payload_dict).encode("utf-8")

    credentials = f"{username}:{password}"
    base64_encoded_creds = base64.b64encode(credentials.encode("utf-8")).decode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Basic {base64_encoded_creds}",
    }

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    ctx = ssl.create_default_context()
    if not verify_ssl:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if hasattr(e, "read") else ""
        raise Exception(f"HTTP Error {e.code}: {error_body}") from e
    except urllib.error.URLError as e:
        raise Exception(f"URL Error: {e.reason}") from e

    try:
        response_json = json.loads(response_body)
    except json.JSONDecodeError as e:
        raise Exception("Failed to parse JSON response from server.") from e

    if target_field not in response_json:
        raise Exception(f"Target field '{target_field}' is missing from the response.")

    extracted_data = response_json[target_field]

    if not extracted_data or not isinstance(extracted_data, str):
        raise Exception(f"Target field '{target_field}' is empty or not a string.")

    return extracted_data


# ---------------------------------------------------------------------------
# LLMService
# ---------------------------------------------------------------------------


class LLMService(BaseLLMClient):
    """OpenAI-compatible LLM client with streaming and retry support.

    Uses a single ``httpx.AsyncClient`` with connection pooling.
    The client is closed on ``await service.close()``.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._llm = settings.llm
        self._base_url = self._llm.base_url.rstrip("/")
        self._timeout = httpx.Timeout(
            connect=10.0,
            read=float(self._llm.timeout_seconds),
            write=10.0,
            pool=5.0,
        )
        self._http_client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._llm.api_key.get_secret_value()}",
                "Content-Type": "application/json",
            },
            timeout=self._timeout,
        )

    # ------------------------------------------------------------------
    # BaseLLMClient implementation
    # ------------------------------------------------------------------

    async def generate(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        """Non-streaming completion.

        Constructs a chat completion request, retries on transient errors,
        and extracts the answer from the first choice.

        Args:
            system_prompt: Model instructions.
            context: Formatted retrieved chunks.
            query: User question.
            max_tokens: Token generation cap.
            temperature: Sampling temperature.

        Returns:
            Complete answer string.

        Raises:
            LLMTimeoutError: On timeout.
            LLMRateLimitError: On HTTP 429 after retries.
            LLMError: On other API errors.
        """
        _log = log.bind(service="LLMService", method="generate", model=self._llm.model_name)
        _log.info("generate_start")

        payload = {
            "model": self._llm.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user_message(context, query)},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        try:
            response = await self._post_with_retry(payload)
            data = response.json()
            answer: str = data["choices"][0]["message"]["content"]
            _log.info("generate_success", tokens=data.get("usage", {}).get("total_tokens", 0))
            return answer
        except (LLMError, LLMTimeoutError, LLMRateLimitError):
            raise
        except Exception as exc:
            _log.error("generate_error", error=str(exc))
            raise LLMError(f"LLM generate failed: {exc}") from exc

    def generate_stream(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Streaming token-by-token generation via SSE.

        Yields content tokens as they arrive from the API.
        Stops on ``data: [DONE]``.

        Args:
            system_prompt: Model instructions.
            context: Formatted retrieved chunks.
            query: User question.
            max_tokens: Token generation cap.

        Yields:
            Non-empty content token strings.

        Raises:
            LLMError: On API error during streaming.
            LLMTimeoutError: On timeout during stream.
        """
        _log = log.bind(service="LLMService", method="generate_stream", model=self._llm.model_name)
        _log.info("generate_stream_start")

        payload = {
            "model": self._llm.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user_message(context, query)},
            ],
            "max_tokens": max_tokens,
            "temperature": self._llm.temperature,
            "stream": True,
        }

        return self._stream_response(payload, _log)

    async def _stream_response(
        self,
        payload: dict,
        _log: structlog.BoundLogger,  # type: ignore[type-arg]
    ) -> AsyncIterator[str]:  # type: ignore[misc]
        """Internal async generator for SSE streaming."""
        try:
            async with self._http_client.stream(
                "POST",
                "/chat/completions",
                json=payload,
                timeout=self._timeout,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    _log.error("stream_http_error", status=response.status_code)
                    raise LLMError(
                        f"LLM stream returned HTTP {response.status_code}: {body.decode()[:200]}"
                    )
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[len("data: ") :]
                    if raw == "[DONE]":
                        _log.info("generate_stream_done")
                        return
                    try:
                        data = json.loads(raw)
                        content: str = data["choices"][0]["delta"].get("content", "")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError):
                        # Malformed SSE chunk — skip silently
                        continue
        except TimeoutError:
            _log.error("generate_stream_timeout")
            raise LLMTimeoutError(
                f"LLM stream timed out after {self._llm.timeout_seconds}s"
            ) from None
        except (LLMError, LLMTimeoutError):
            raise
        except Exception as exc:
            _log.error("generate_stream_error", error=str(exc))
            raise LLMError(f"LLM streaming failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Shared HTTP call with retry
    # ------------------------------------------------------------------

    async def _post_with_retry(self, payload: dict) -> httpx.Response:
        """POST to /chat/completions with tenacity retry.

        Handles HTTP 429 by reading the Retry-After header.
        Wraps transport errors as LLMError.

        Args:
            payload: JSON-serialisable request body.

        Returns:
            The ``httpx.Response`` object (2xx).

        Raises:
            LLMTimeoutError: On asyncio.TimeoutError.
            LLMRateLimitError: On HTTP 429 after all retries.
            LLMError: On non-2xx responses or transport errors.
        """
        for attempt in range(1, 4):  # 3 attempts
            try:
                response = await asyncio.wait_for(
                    self._http_client.post("/chat/completions", json=payload),
                    timeout=self._llm.timeout_seconds,
                )
            except TimeoutError:
                log.error("llm_timeout", attempt=attempt)
                if attempt == 3:
                    raise LLMTimeoutError(
                        f"LLM timed out after {self._llm.timeout_seconds}s"
                    ) from None
                await asyncio.sleep(2 ** (attempt - 1))  # 1s, 2s
                continue
            except httpx.HTTPError as exc:
                log.error("llm_http_transport_error", attempt=attempt, error=str(exc))
                if attempt == 3:
                    raise LLMError(f"HTTP transport error: {exc}") from exc
                await asyncio.sleep(2 ** (attempt - 1))
                continue

            if response.status_code == 429:
                retry_after = float(response.headers.get("Retry-After", 2 ** (attempt - 1)))
                log.warning("llm_rate_limited", retry_after=retry_after, attempt=attempt)
                if attempt == 3:
                    raise LLMRateLimitError("LLM rate limited after 3 attempts")
                await asyncio.sleep(retry_after)
                continue

            if response.status_code >= 400:
                body = response.text[:500]
                log.error("llm_http_error", status=response.status_code, body=body)
                raise LLMError(f"LLM API error {response.status_code}: {body}")

            return response

        # Should never be reached
        raise LLMError("LLM request failed after 3 attempts")

    # Kept for interface compatibility — the actual retry is inline in _post_with_retry
    async def _post_completion(self, payload: dict) -> httpx.Response:
        """Alias for ``_post_with_retry``. Part of the public interface contract."""
        return await self._post_with_retry(payload)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying httpx.AsyncClient cleanly."""
        await self._http_client.aclose()
        log.info("llm_client_closed")


# --- Extension Points ---
# 1. Replace with Anthropic Claude: implement ``AnthropicLLMService(BaseLLMClient)``
#    that calls the Anthropic Messages API.  The streaming format differs (JSON
#    events vs SSE text/event-stream).
# 2. Replace with Google Gemini: use ``google-generativeai`` async client.
# 3. Add token counting: decode ``usage.total_tokens`` from the response and
#    emit it as a Prometheus counter or structlog field.
# 4. Add response caching: before posting, hash (system_prompt + context + query)
#    and check a Redis cache; store the response on miss.
# 5. Prompt versioning: inject a ``prompt_version`` field into every request
#    payload so A/B testing and offline evaluation can link answers to prompts.
