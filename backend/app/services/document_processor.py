"""
Document processing: text extraction, PDF handling, and metadata preservation.
"""
import base64
import hashlib
import uuid
import time
from typing import List, Tuple, Optional, Dict, Any
import fitz  # PyMuPDF

from app.config import settings
from app.models import ChunkMetadata, DocumentChunk, DocumentSource
from app.services.chunking import chunking_service


class DocumentProcessor:
    """Handles document text extraction, chunking, and embedding preparation."""

    def __init__(self):
        pass  # Chunking delegated to ChunkingService

    def extract_text_from_pdf(self, pdf_base64: str) -> Tuple[str, int]:
        """
        Extract text from a base64-encoded PDF.
        Returns (full_text, total_pages).
        """
        pdf_bytes = base64.b64decode(pdf_base64)
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = doc.page_count
        text_parts = []
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                text_parts.append(f"[PAGE {page_num + 1}]\n{text}")
        doc.close()
        return "\n\n".join(text_parts), total_pages

    def chunk_text(
        self,
        text: str,
        title: str,
        document_id: str,
        source: DocumentSource,
        page_number: Optional[int] = None,
        section: Optional[str] = None
    ) -> List[Tuple[str, ChunkMetadata]]:
        """
        Chunk text with overlap using token-based splitting.
        Delegates to ChunkingService for consistency.
        Returns list of (chunk_text, metadata).
        """
        return chunking_service.chunk_text(
            text=text,
            title=title,
            document_id=document_id,
            source=source,
            page_number=page_number,
            section=section
        )

    async def process_document(
        self,
        title: str,
        text: Optional[str] = None,
        pdf_base64: Optional[str] = None,
        source: DocumentSource = DocumentSource.TEXT,
    ) -> Tuple[List[DocumentChunk], int, float]:
        """
        Process a document: extract, chunk, and prepare for embedding.
        Returns (chunks, total_pages, processing_time_ms).
        """
        start_time = time.perf_counter()
        document_id = str(uuid.uuid4())[:8]

        # Extract text
        if source == DocumentSource.PDF and pdf_base64:
            full_text, total_pages = self.extract_text_from_pdf(pdf_base64)
        elif text:
            full_text = text
            total_pages = 1
        else:
            raise ValueError("Either text or pdf_base64 must be provided")

        if not full_text.strip():
            raise ValueError("Document contains no extractable text")

        # Chunk text
        chunk_data = self.chunk_text(full_text, title, document_id, source)

        # Build DocumentChunk objects (without embeddings - done separately)
        chunks = []
        for chunk_text, metadata in chunk_data:
            chunk = DocumentChunk(
                id=metadata.chunk_id,
                text=chunk_text,
                embedding=[],  # Will be filled by embedding service
                metadata=metadata,
            )
            chunks.append(chunk)

        processing_time_ms = (time.perf_counter() - start_time) * 1000
        return chunks, total_pages, processing_time_ms


# Singleton instance
document_processor = DocumentProcessor()