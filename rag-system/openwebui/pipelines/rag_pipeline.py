"""External OpenWebUI Pipelines worker bridge (Mode B2)."""

from __future__ import annotations

from collections.abc import Generator, Iterator
import json
import os
from typing import Any, cast

import httpx
from pydantic import BaseModel


class Pipeline:
    class Valves(BaseModel):
        RAG_BASE_URL: str = "http://rag-api:8000"
        RAG_API_KEY: str = ""
        DEFAULT_TENANT_ID: str = "default"
        TOP_K: int = 5
        RETRIEVAL_MODE: str = "hybrid"
        SHOW_CITATIONS: bool = True

    def __init__(self):
        self.name = "RAG System"
        self.valves = self.Valves(
            RAG_BASE_URL=os.getenv("RAG_BASE_URL", "http://rag-api:8000"),
            RAG_API_KEY=os.getenv("RAG_API_KEY", ""),
            DEFAULT_TENANT_ID=os.getenv("RAG_DEFAULT_TENANT", "default"),
            TOP_K=int(os.getenv("RAG_TOP_K", "5")),
            RETRIEVAL_MODE=os.getenv("RAG_RETRIEVAL_MODE", "hybrid"),
            SHOW_CITATIONS=os.getenv("RAG_SHOW_CITATIONS", "true").lower() == "true",
        )
        self.client: httpx.Client | None = None

    async def on_startup(self):
        headers = {"Content-Type": "application/json"}
        if self.valves.RAG_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.RAG_API_KEY}"
        self.client = httpx.Client(
            base_url=self.valves.RAG_BASE_URL,
            headers=headers,
            timeout=60.0,
        )

    async def on_shutdown(self):
        if self.client:
            self.client.close()
            self.client = None

    def pipe(
        self,
        user_message: str,
        model_id: str,
        messages: list[dict],
        body: dict,
    ) -> str | Generator | Iterator:
        del messages

        client = self.client or httpx.Client(base_url=self.valves.RAG_BASE_URL, timeout=60.0)
        created_client = self.client is None
        try:
            mode = self._to_retrieval_mode(model_id)
            payload = {
                "query": user_message,
                "tenant_id": body.get("tenant_id", self.valves.DEFAULT_TENANT_ID),
                "top_k": max(1, min(int(body.get("top_k", self.valves.TOP_K)), 20)),
                "retrieval_mode": mode,
                "filters": body.get("filters", {}),
                "stream": bool(body.get("stream", False)),
            }

            if payload["stream"]:
                return self._stream_response(client, payload)

            response = client.post("/api/v1/query", json=payload)
            response.raise_for_status()
            data = response.json()
            answer = str(data.get("answer", ""))
            if self.valves.SHOW_CITATIONS:
                answer = self._append_citations(answer, data)
            return answer
        finally:
            if created_client:
                client.close()

    def _stream_response(self, client: httpx.Client, payload: dict) -> Iterator[str]:
        with client.stream("POST", "/api/v1/query/stream", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    yield line.decode("utf-8", errors="ignore")
                else:
                    yield line

    @staticmethod
    def _to_retrieval_mode(model_id: str) -> str:
        mapping = {
            "rag-hybrid": "hybrid",
            "rag-dense": "dense",
            "rag-sparse": "sparse",
        }
        key = model_id.strip().lower()
        if key in mapping:
            return mapping[key]
        for separator in ("/", ":", "."):
            if separator in key:
                key = key.rsplit(separator, 1)[-1]
                if key in mapping:
                    return mapping[key]
        return "hybrid"

    @staticmethod
    def _append_citations(answer: str, payload: dict) -> str:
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
            metadata = source_dict.get("metadata", {})
            lines.append(
                f"[{idx}] chunk={chunk_id} score={score} metadata={json.dumps(metadata, ensure_ascii=False)}"
            )
        return "\n".join(lines)
