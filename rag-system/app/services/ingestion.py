"""Document ingestion and chunking services."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

import structlog
import tiktoken

from app.core.config import Settings
from app.core.exceptions import (
    ChunkingError,
    DocumentParseError,
    DuplicateDocumentError,
    IngestionError,
)
from app.interfaces.embedder import BaseEmbedder
from app.models.api_schemas import IngestResponseSchema
from app.models.domain import TextChunk
from app.models.enums import ChunkingStrategy, DocumentStatus
from app.services.graph_store import GraphStoreService
from app.services.metadata import MetadataService
from app.services.retrieval import RetrievalService


logger = structlog.get_logger(__name__)


class ChunkingService:
    """Handles chunking strategies for ingestion."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._chunking = settings.chunking
        self._encoder = tiktoken.get_encoding("cl100k_base")

    def chunk_by_fixed_token(
        self,
        text: str,
        target_tokens: int,
        overlap_tokens: int,
        document_id: str,
        tenant_id: str,
        base_metadata: dict,
    ) -> list[TextChunk]:
        """Sliding-window chunking using tiktoken token windows."""
        if not text.strip():
            return []

        token_ids = self._encoder.encode(text)
        if not token_ids:
            return []

        step = max(1, target_tokens - overlap_tokens)
        chunks: list[TextChunk] = []
        chunk_index = 0

        for start in range(0, len(token_ids), step):
            end = min(start + target_tokens, len(token_ids))
            window_ids = token_ids[start:end]
            token_count = len(window_ids)
            if token_count < self._chunking.min_tokens:
                continue

            chunk_text = self._encoder.decode(window_ids).strip()
            if not chunk_text:
                continue

            metadata = dict(base_metadata)
            metadata["strategy"] = ChunkingStrategy.FIXED_TOKEN.value

            chunks.append(
                TextChunk(
                    chunk_id=str(uuid4()),
                    document_id=document_id,
                    tenant_id=tenant_id,
                    content=chunk_text,
                    token_count=token_count,
                    chunk_index=chunk_index,
                    metadata=metadata,
                )
            )
            chunk_index += 1

            if end >= len(token_ids):
                break

        return chunks

    def chunk_by_docling(
        self,
        docling_document: Any,
        document_id: str,
        tenant_id: str,
        base_metadata: dict,
    ) -> list[TextChunk]:
        """Chunk by grouping Docling text items until target token size is reached."""
        items = self._extract_docling_items(docling_document)
        if not items:
            return []

        chunks: list[TextChunk] = []
        buffer_texts: list[str] = []
        buffer_tokens = 0
        chunk_index = 0
        current_page: int | None = None
        current_section: str | None = None

        for item in items:
            item_text = self._item_text(item)
            if not item_text:
                continue

            item_tokens = len(self._encoder.encode(item_text))
            if item_tokens == 0:
                continue

            item_page = self._item_page(item)
            item_section = self._item_section(item)

            if current_page is None:
                current_page = item_page
            if current_section is None:
                current_section = item_section

            if buffer_texts and buffer_tokens + item_tokens > self._chunking.target_tokens:
                flushed = self._flush_docling_chunk(
                    buffer_texts=buffer_texts,
                    token_count=buffer_tokens,
                    chunk_index=chunk_index,
                    page=current_page,
                    section=current_section,
                    document_id=document_id,
                    tenant_id=tenant_id,
                    base_metadata=base_metadata,
                )
                if flushed is not None:
                    chunks.append(flushed)
                    chunk_index += 1
                buffer_texts = []
                buffer_tokens = 0
                current_page = item_page
                current_section = item_section

            buffer_texts.append(item_text)
            buffer_tokens += item_tokens
            if item_page is not None:
                current_page = item_page
            if item_section is not None:
                current_section = item_section

        flushed = self._flush_docling_chunk(
            buffer_texts=buffer_texts,
            token_count=buffer_tokens,
            chunk_index=chunk_index,
            page=current_page,
            section=current_section,
            document_id=document_id,
            tenant_id=tenant_id,
            base_metadata=base_metadata,
        )
        if flushed is not None:
            chunks.append(flushed)

        return chunks

    def _flush_docling_chunk(
        self,
        buffer_texts: list[str],
        token_count: int,
        chunk_index: int,
        page: int | None,
        section: str | None,
        document_id: str,
        tenant_id: str,
        base_metadata: dict,
    ) -> TextChunk | None:
        if not buffer_texts or token_count < self._chunking.min_tokens:
            return None

        content = "\n".join(buffer_texts).strip()
        if not content:
            return None

        metadata = dict(base_metadata)
        metadata["strategy"] = ChunkingStrategy.DOCLING_NATIVE.value
        if page is not None:
            metadata["page"] = page
        if section is not None:
            metadata["section"] = section

        return TextChunk(
            chunk_id=str(uuid4()),
            document_id=document_id,
            tenant_id=tenant_id,
            content=content,
            token_count=token_count,
            chunk_index=chunk_index,
            metadata=metadata,
        )

    def _extract_docling_items(self, docling_document: Any) -> list[Any]:
        texts = getattr(docling_document, "texts", None)
        if isinstance(texts, list) and texts:
            return texts

        iterate_items = getattr(docling_document, "iterate_items", None)
        if callable(iterate_items):
            return [item for item, _level in iterate_items()]

        return []

    @staticmethod
    def _item_text(item: Any) -> str:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            return text.strip()
        return ""

    @staticmethod
    def _item_page(item: Any) -> int | None:
        prov = getattr(item, "prov", None)
        if isinstance(prov, list) and prov:
            page_no = getattr(prov[0], "page_no", None)
            if isinstance(page_no, int):
                return page_no
        page_no = getattr(item, "page_no", None)
        if isinstance(page_no, int):
            return page_no
        return None

    @staticmethod
    def _item_section(item: Any) -> str | None:
        label = getattr(item, "label", None)
        if label is None:
            return None
        return str(label)


class IngestionService:
    """Ingestion pipeline orchestrator."""

    def __init__(
        self,
        embedding_service: BaseEmbedder,
        retrieval_service: RetrievalService,
        metadata_service: MetadataService,
        settings: Settings,
        chunking_service: ChunkingService,
        graph_service: GraphStoreService | None = None,
    ) -> None:
        self._embedding_service = embedding_service
        self._retrieval_service = retrieval_service
        self._metadata_service = metadata_service
        self._settings = settings
        self._chunking_service = chunking_service
        self._graph_service = graph_service

    async def ingest(
        self,
        file_bytes: bytes,
        file_name: str,
        tenant_id: str,
        metadata: dict,
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.DOCLING_NATIVE,
    ) -> IngestResponseSchema:
        """Ingest a document through parse → chunk → embed → upsert."""
        if not file_bytes:
            raise IngestionError("Cannot ingest an empty file")

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        existing = await self._metadata_service.get_document_by_hash(tenant_id, file_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Document already exists for tenant {tenant_id!r} (document_id={existing.id})"
            )

        document = await self._metadata_service.create_document(
            tenant_id=tenant_id,
            file_name=file_name,
            file_hash=file_hash,
            metadata=metadata,
        )

        try:
            await self._metadata_service.update_document_status(
                document.id, DocumentStatus.PROCESSING
            )

            parsed_doc = await self._parse_with_docling(file_bytes=file_bytes, file_name=file_name)
            chunks = self._build_chunks(
                parsed_doc=parsed_doc,
                chunking_strategy=chunking_strategy,
                document_id=document.id,
                tenant_id=tenant_id,
                metadata=metadata,
            )
            if not chunks:
                raise ChunkingError("No chunks were generated from the document")

            await self._embed_chunks(chunks)
            await self._retrieval_service.upsert_chunks(chunks)
            if self._graph_service is not None and self._settings.graph.enabled:
                await self._graph_service.index_chunks(chunks)

            await self._metadata_service.update_document_status(
                document.id,
                DocumentStatus.INDEXED,
                chunk_count=len(chunks),
            )

            return IngestResponseSchema(
                document_id=document.id,
                status=DocumentStatus.INDEXED,
                chunk_count=len(chunks),
                message="Document ingested and indexed successfully",
            )
        except Exception:
            await self._metadata_service.update_document_status(document.id, DocumentStatus.FAILED)
            raise

    async def _parse_with_docling(self, file_bytes: bytes, file_name: str) -> Any:
        try:
            from docling.document_converter import DocumentConverter
        except Exception as exc:  # pragma: no cover - import error is environment-specific
            raise DocumentParseError(f"Docling is not available: {exc}") from exc

        suffix = Path(file_name).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            try:
                converter = DocumentConverter()
                result = converter.convert(tmp.name)
                return result.document
            except Exception as exc:
                raise DocumentParseError(f"Docling failed to parse {file_name!r}: {exc}") from exc

    def _build_chunks(
        self,
        parsed_doc: Any,
        chunking_strategy: ChunkingStrategy,
        document_id: str,
        tenant_id: str,
        metadata: dict,
    ) -> list[TextChunk]:
        if chunking_strategy == ChunkingStrategy.DOCLING_NATIVE:
            chunks = self._chunking_service.chunk_by_docling(
                docling_document=parsed_doc,
                document_id=document_id,
                tenant_id=tenant_id,
                base_metadata=metadata,
            )
            if chunks:
                return chunks

        markdown = (
            parsed_doc.export_to_markdown() if hasattr(parsed_doc, "export_to_markdown") else ""
        )
        if not isinstance(markdown, str) or not markdown.strip():
            raise ChunkingError("Docling did not produce text content for fixed-token chunking")

        return self._chunking_service.chunk_by_fixed_token(
            text=markdown,
            target_tokens=self._settings.chunking.target_tokens,
            overlap_tokens=self._settings.chunking.overlap_tokens,
            document_id=document_id,
            tenant_id=tenant_id,
            base_metadata=metadata,
        )

    async def _embed_chunks(self, chunks: list[TextChunk]) -> None:
        batch_size = self._settings.embedding.batch_size

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.content for chunk in batch]
            dense_vectors, sparse_vectors = await asyncio.gather(
                self._embedding_service.embed_dense(texts),
                self._embedding_service.embed_sparse(texts),
            )
            for chunk, dense, sparse in zip(batch, dense_vectors, sparse_vectors, strict=True):
                chunk.dense_vector = dense
                chunk.sparse_vector = sparse
