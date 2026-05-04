"""
Abstract BaseLLMClient contract.

The client wraps any OpenAI-compatible LLM backend (OpenAI, vLLM, Ollama,
LiteLLM). Swapping providers requires only a ``base_url`` + ``model_name``
change in the environment — no code changes.

``generate_stream`` follows the SSE token-by-token pattern used by the
streaming query endpoint.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class BaseLLMClient(ABC):
    """Contract for OpenAI-compatible LLM text generation.

    Both methods accept a structured prompt decomposed into:
    - ``system_prompt``: Instructions / persona for the model.
    - ``context``: Concatenated retrieved chunks formatted as reference text.
    - ``query``: The user's original question.

    This decomposition allows concrete implementations to build the correct
    message structure for chat completions (system / user messages).
    """

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        """Non-streaming generation.

        Args:
            system_prompt: Model instructions (role, citation style, etc.).
            context: Formatted retrieved chunks as reference material.
            query: User's natural-language question.
            max_tokens: Hard cap on generated tokens.
            temperature: Sampling temperature (low = more deterministic).

        Returns:
            Complete answer string.

        Raises:
            LLMError: On API error or unexpected response format.
            LLMTimeoutError: If the provider exceeds ``settings.llm.timeout_seconds``.
        """
        ...

    @abstractmethod
    def generate_stream(
        self,
        system_prompt: str,
        context: str,
        query: str,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Streaming token-by-token generation for SSE responses.

        Args:
            system_prompt: Model instructions.
            context: Formatted retrieved chunks.
            query: User's question.
            max_tokens: Hard cap on generated tokens.

        Yields:
            String token chunks as they arrive from the provider.

        Raises:
            LLMError: On API error during streaming.
        """
        ...
