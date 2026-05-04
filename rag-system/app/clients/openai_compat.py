"""
OpenAI-compatible HTTP client.

Uses ``httpx.AsyncClient`` (not the openai SDK) for maximum flexibility:
  - Works with OpenAI, vLLM, Ollama, LiteLLM by changing base_url
  - Full control over timeout, retries, and streaming
  - No vendor lock-in

Implements ``BaseLLMClient``.

Implemented in Phase 2.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.interfaces.llm_client import BaseLLMClient


class OpenAICompatClient(BaseLLMClient):
    """httpx-based OpenAI-compatible LLM client. Implemented in Phase 2."""

    def __init__(self) -> None:
        raise NotImplementedError("OpenAICompatClient implemented in Phase 2.")

    async def generate(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        raise NotImplementedError

    def generate_stream(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        del system_prompt, context, query, max_tokens
        raise NotImplementedError
