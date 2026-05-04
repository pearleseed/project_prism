"""Unit tests for ingestion and chunking behavior."""

from __future__ import annotations

import hashlib
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from app.core.config import Settings
from app.core.exceptions import ChunkingError, DuplicateDocumentError, IngestionError
from app.models.enums import ChunkingStrategy, DocumentStatus
from app.services.ingestion import ChunkingService, IngestionService


def _settings() -> Settings:
    settings = Settings()
    settings.chunking.min_tokens = 1
    settings.chunking.target_tokens = 6
    settings.chunking.overlap_tokens = 2
    settings.embedding.batch_size = 2
    return settings


def _ingestion_service(
    *,
    fake_metadata_service: Any,
    mock_embedding_service: Any,
    fake_retriever: Any,
    graph_service: Any | None = None,
) -> IngestionService:
    settings = _settings()
    settings.graph.enabled = graph_service is not None
    return IngestionService(
        embedding_service=mock_embedding_service,
        retrieval_service=fake_retriever,
        metadata_service=fake_metadata_service,
        settings=settings,
        chunking_service=ChunkingService(settings),
        graph_service=graph_service,
    )


class FakeGraphService:
    def __init__(self) -> None:
        self.indexed_chunks: list[Any] = []

    async def index_chunks(self, chunks: list[Any]) -> None:
        self.indexed_chunks.extend(chunks)


def test_fixed_token_chunking_adds_metadata() -> None:
    service = ChunkingService(_settings())

    chunks = service.chunk_by_fixed_token(
        text="one two three four five six seven eight",
        target_tokens=4,
        overlap_tokens=1,
        document_id="doc-1",
        tenant_id="tenant-acme",
        base_metadata={"document_type": "manual"},
    )

    assert chunks
    assert chunks[0].tenant_id == "tenant-acme"
    assert chunks[0].metadata["document_type"] == "manual"
    assert chunks[0].metadata["strategy"] == ChunkingStrategy.FIXED_TOKEN.value


def test_docling_chunking_extracts_page_and_section() -> None:
    service = ChunkingService(_settings())
    docling_doc = SimpleNamespace(
        texts=[
            SimpleNamespace(
                text="Safety limits",
                prov=[SimpleNamespace(page_no=3)],
                label="Header",
            ),
            SimpleNamespace(text="Transformer temperature", page_no=4, label="Body"),
        ]
    )

    chunks = service.chunk_by_docling(
        docling_document=docling_doc,
        document_id="doc-1",
        tenant_id="tenant-acme",
        base_metadata={},
    )

    assert len(chunks) == 1
    assert "Safety limits" in chunks[0].content
    assert chunks[0].metadata["page"] == 4
    assert chunks[0].metadata["section"] == "Body"


async def test_ingest_empty_file_raises_before_metadata(
    fake_metadata_service, mock_embedding_service, fake_retriever
) -> None:
    service = _ingestion_service(
        fake_metadata_service=fake_metadata_service,
        mock_embedding_service=mock_embedding_service,
        fake_retriever=fake_retriever,
    )

    with pytest.raises(IngestionError, match="empty file"):
        await service.ingest(b"", "empty.txt", "tenant-acme", {}, ChunkingStrategy.FIXED_TOKEN)

    assert fake_metadata_service.created_documents == []


async def test_ingest_duplicate_file_raises(
    fake_metadata_service, mock_embedding_service, fake_retriever
) -> None:
    file_bytes = b"duplicate content"
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    fake_metadata_service.documents_by_hash[("tenant-acme", file_hash)] = SimpleNamespace(
        id="doc-old"
    )
    service = _ingestion_service(
        fake_metadata_service=fake_metadata_service,
        mock_embedding_service=mock_embedding_service,
        fake_retriever=fake_retriever,
    )

    with pytest.raises(DuplicateDocumentError):
        await service.ingest(
            file_bytes,
            "manual.txt",
            "tenant-acme",
            {},
            ChunkingStrategy.FIXED_TOKEN,
        )


async def test_ingest_embeds_and_upserts_chunks(
    fake_metadata_service, mock_embedding_service, fake_retriever
) -> None:
    service = _ingestion_service(
        fake_metadata_service=fake_metadata_service,
        mock_embedding_service=mock_embedding_service,
        fake_retriever=fake_retriever,
    )

    async def _parse_with_docling(self: IngestionService, file_bytes: bytes, file_name: str):
        del self, file_bytes, file_name
        return SimpleNamespace(export_to_markdown=lambda: "one two three four five six seven")

    object.__setattr__(service, "_parse_with_docling", MethodType(_parse_with_docling, service))

    response = await service.ingest(
        b"one two three four five six seven",
        "manual.txt",
        "tenant-acme",
        {"document_type": "manual"},
        ChunkingStrategy.FIXED_TOKEN,
    )

    assert response.status == DocumentStatus.INDEXED
    assert response.chunk_count == len(fake_retriever.upserted_chunks)
    assert all(chunk.dense_vector is not None for chunk in fake_retriever.upserted_chunks)
    assert fake_metadata_service.status_updates[-1] == ("doc-1", DocumentStatus.INDEXED, 2)


async def test_ingest_indexes_property_graph_when_enabled(
    fake_metadata_service, mock_embedding_service, fake_retriever
) -> None:
    graph_service = FakeGraphService()
    service = _ingestion_service(
        fake_metadata_service=fake_metadata_service,
        mock_embedding_service=mock_embedding_service,
        fake_retriever=fake_retriever,
        graph_service=graph_service,
    )

    async def _parse_with_docling(self: IngestionService, file_bytes: bytes, file_name: str):
        del self, file_bytes, file_name
        return SimpleNamespace(export_to_markdown=lambda: "one two three four five six seven")

    object.__setattr__(service, "_parse_with_docling", MethodType(_parse_with_docling, service))

    response = await service.ingest(
        b"one two three four five six seven",
        "manual.txt",
        "tenant-acme",
        {"document_type": "manual"},
        ChunkingStrategy.FIXED_TOKEN,
    )

    assert response.status == DocumentStatus.INDEXED
    assert graph_service.indexed_chunks
    assert len(graph_service.indexed_chunks) == len(fake_retriever.upserted_chunks)


async def test_ingest_marks_document_failed_when_chunking_fails(
    fake_metadata_service, mock_embedding_service, fake_retriever
) -> None:
    service = _ingestion_service(
        fake_metadata_service=fake_metadata_service,
        mock_embedding_service=mock_embedding_service,
        fake_retriever=fake_retriever,
    )

    async def _parse_with_docling(self: IngestionService, file_bytes: bytes, file_name: str):
        del self, file_bytes, file_name
        return SimpleNamespace(export_to_markdown=lambda: "")

    object.__setattr__(service, "_parse_with_docling", MethodType(_parse_with_docling, service))

    with pytest.raises(ChunkingError):
        await service.ingest(
            b"content",
            "manual.txt",
            "tenant-acme",
            {},
            ChunkingStrategy.FIXED_TOKEN,
        )

    assert fake_metadata_service.status_updates[-1] == ("doc-1", DocumentStatus.FAILED, None)
