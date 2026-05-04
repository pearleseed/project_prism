"""OpenWebUI Function Pipe for calling native RAG query endpoint (Mode B1)."""

from __future__ import annotations

from typing import Any, cast

from fastapi import Request
import httpx
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        RAG_BASE_URL: str = Field(default="http://rag-api:8000")
        RAG_API_KEY: str = Field(default="")
        DEFAULT_TENANT_ID: str = Field(default="default")
        TOP_K: int = Field(default=5)
        RETRIEVAL_MODE: str = Field(default="hybrid")
        SHOW_CITATIONS: bool = Field(default=True)

    def __init__(self):
        self.valves = self.Valves()

    async def pipes(self):
        return [
            {"id": "rag-hybrid", "name": "RAG Hybrid"},
            {"id": "rag-dense", "name": "RAG Dense"},
            {"id": "rag-sparse", "name": "RAG Sparse"},
        ]

    async def pipe(self, body: dict, __user__: dict, __request__: Request):
        del __request__

        query = self._latest_user_message(body.get("messages", []))
        if not query:
            return "No user message was provided."

        tenant_id = str(__user__.get("id") or self.valves.DEFAULT_TENANT_ID)
        top_k = int(body.get("top_k") or self.valves.TOP_K)
        top_k = max(1, min(top_k, 20))

        model = str(body.get("model") or "rag-hybrid")
        retrieval_mode = self._to_retrieval_mode(model)

        payload = {
            "query": query,
            "tenant_id": tenant_id,
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "filters": {},
            "stream": False,
        }

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.valves.RAG_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.RAG_API_KEY}"

        async with httpx.AsyncClient(base_url=self.valves.RAG_BASE_URL, timeout=60.0) as client:
            response = await client.post("/api/v1/query", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        content = str(data.get("answer", ""))
        if self.valves.SHOW_CITATIONS:
            content = self._append_citations(content, data)

        return {
            "id": f"chatcmpl-{data.get('query_id', 'rag')}",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }

    @staticmethod
    def _latest_user_message(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()
        return ""

    @staticmethod
    def _to_retrieval_mode(model: str) -> str:
        mapping = {
            "rag-hybrid": "hybrid",
            "rag-dense": "dense",
            "rag-sparse": "sparse",
        }
        key = model.strip().lower()
        if key in mapping:
            return mapping[key]
        for separator in ("/", ":", "."):
            if separator in key:
                key = key.rsplit(separator, 1)[-1]
                if key in mapping:
                    return mapping[key]
        return "hybrid"

    @staticmethod
    def _append_citations(answer: str, payload: dict[str, Any]) -> str:
        sources = payload.get("sources", [])
        if not isinstance(sources, list) or not sources:
            return answer

        lines = [answer, "", "Sources:"]
        for idx, source in enumerate(sources, start=1):
            if not isinstance(source, dict):
                continue
            source_dict = cast(dict[str, Any], source)
            chunk_id = source_dict.get("chunk_id", "unknown")
            score = source_dict.get("rerank_score", 0.0)
            lines.append(f"[{idx}] chunk={chunk_id} score={score}")
        return "\n".join(lines)
