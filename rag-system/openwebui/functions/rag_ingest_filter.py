"""OpenWebUI Filter for intercepting file uploads and forwarding to native RAG ingestion."""

from typing import Optional, Any, List
from pydantic import BaseModel, Field
from fastapi import Request
import httpx
import base64
import json
import asyncio


class Filter:
    class Valves(BaseModel):
        RAG_BASE_URL: str = Field(default="http://rag-api:8000")
        RAG_API_KEY: str = Field(default="")
        DEFAULT_TENANT_ID: str = Field(default="default")
        CHUNKING_STRATEGY: str = Field(default="docling_native")

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(
        self, body: dict, __user__: Optional[dict] = None, __request__: Optional[Request] = None
    ) -> dict:
        """
        Intercept the incoming message to detect attached files.
        If files are present, they are forwarded to the RAG backend for ingestion.
        """
        messages = body.get("messages", [])
        if not messages:
            return body

        latest_message = messages[-1]
        if latest_message.get("role") != "user":
            return body

        # Extract tenant ID
        tenant_id = self.valves.DEFAULT_TENANT_ID
        if __user__ and "id" in __user__:
            tenant_id = str(__user__["id"])

        # Check for files/images in the message (OpenWebUI format)
        files_to_ingest = []

        # Depending on OpenWebUI version, files might be in `files` or inside a multi-modal content array.
        if isinstance(latest_message.get("content"), list):
            for item in latest_message["content"]:
                if item.get("type") in ["image_url", "file_url"] and "url" in item:
                    # In a real implementation, you would download this URL or extract the base64 data
                    # and construct a multipart/form-data upload.
                    url_or_b64 = item.get("url", "")
                    if url_or_b64.startswith("data:"):
                        files_to_ingest.append({"name": "upload_file", "data": url_or_b64})

        # Process each file found
        if files_to_ingest:
            # Inject a system notification letting the user know the file is being processed
            notification = f"\n\n[System: Forwarding {len(files_to_ingest)} file(s) to RAG System (Tenant: {tenant_id}) for processing. Status: PENDING]"

            if isinstance(latest_message["content"], str):
                latest_message["content"] += notification
            elif isinstance(latest_message["content"], list):
                latest_message["content"].append({"type": "text", "text": notification})

            # Fire and forget the ingestion process to avoid blocking the chat
            asyncio.create_task(self._forward_to_ingestion(tenant_id, files_to_ingest))

        return body

    async def _forward_to_ingestion(self, tenant_id: str, files: List[dict]):
        """
        Asynchronously sends the file data to the RAG backend via POST /api/v1/ingest.
        """
        headers = {}
        if self.valves.RAG_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.RAG_API_KEY}"

        # Note: This is a placeholder for actual multipart/form-data assembly.
        # It assumes extraction of base64 to binary and using httpx to upload.
        # In a complete implementation, you'll decode the base64 and pass it in the `files=` param of httpx.

        # async with httpx.AsyncClient() as client:
        #     for file_info in files:
        #         # Decode b64 and send
        #         # await client.post(f"{self.valves.RAG_BASE_URL}/api/v1/ingest", data={"tenant_id": tenant_id}, files={"file": ...})
        #         pass

        pass

    async def outlet(
        self, body: dict, __user__: Optional[dict] = None, __request__: Optional[Request] = None
    ) -> dict:
        """
        Post-processing of LLM response. (Not needed for ingestion tracking)
        """
        return body
