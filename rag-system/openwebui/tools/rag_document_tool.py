"""Allows the LLM to query the status of uploaded documents (PENDING, PROCESSING, INDEXED, FAILED) within the RAG backend."""

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
import httpx
import json


class Tools:
    class Valves(BaseModel):
        RAG_BASE_URL: str = Field(
            default="http://rag-api:8000", description="Base URL of the RAG backend"
        )
        RAG_API_KEY: str = Field(
            default="", description="Service key or JWT token for authentication"
        )
        DEFAULT_TENANT_ID: str = Field(default="default", description="Fallback tenant ID")

    def __init__(self):
        self.valves = self.Valves()

    async def get_document_status(self, tenant_id: Optional[str] = None) -> str:
        """
        Retrieves the list of documents and their processing statuses from the RAG system.
        Call this tool when the user asks about the status of their documents or wants to see a list of uploaded files.

        :param tenant_id: The tenant ID. If not provided, it falls back to the default configured tenant.
        :return: A JSON string containing document metadata and statuses.
        """
        target_tenant = tenant_id if tenant_id else self.valves.DEFAULT_TENANT_ID

        headers = {"Content-Type": "application/json"}
        if self.valves.RAG_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.RAG_API_KEY}"

        # Fetch the first page of documents
        url = f"{self.valves.RAG_BASE_URL}/api/v1/documents?page=1&page_size=50"

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, headers=headers)

                # Handling generic 401/403 or other errors
                if response.status_code != 200:
                    return f"Error retrieving documents: API returned status {response.status_code}. Detail: {response.text}"

                data = response.json()
                items = data.get("items", [])

                if not items:
                    return f"No documents found for tenant '{target_tenant}'."

                # Format a concise summary to return to the LLM
                summary = []
                for item in items:
                    doc_id = item.get("id", "Unknown")
                    name = item.get("metadata", {}).get("filename", "Unknown File")
                    status = item.get("status", "UNKNOWN")
                    summary.append({"id": doc_id, "name": name, "status": status})

                return json.dumps({"tenant_id": target_tenant, "documents": summary}, indent=2)

        except Exception as e:
            return f"An error occurred while connecting to the RAG system: {str(e)}"
