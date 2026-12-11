"""
Document processing: text extraction, chunking, and embedding generation.
"""
import base64
import hashlib
import uuid
from typing import List, Tuple, Optional
import tiktoken
import pymupdf as fitz
import google.generativeai as genai

from config import settings
from models import ChunkMetadata, DocumentChunk, DocumentSource


class DocumentProcessor:
    """Handles document text extraction, chunking, and embedding."""

    def __init__(self):
        # Configure Gemini
        genai.configure(api_key=settings.gemini_api_key)
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def extract_text_from_pdf(self, pdf_base64: str) -> str:
        """Extract text from a base64-encoded PDF."""
        pdf_bytes = base64.b64decode(pdf_base64)
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        doc.close()
        return "\n\n".join(text_parts)

    def chunk_text(
        self,
        text: str,
        title: str,
        document_id: str,
        source: DocumentSource,
        section: Optional[str] = None
    ) -> List[Tuple[str, ChunkMetadata]]:
        """
        Chunk text with overlap using token-based splitting.
        Returns list of (chunk_text, metadata).
        """
        tokens = self.encoding.encode(text)
        chunk_size = settings.chunk_size
        overlap = settings.chunk_overlap

        if len(tokens) <= chunk_size:
            # Single chunk
            metadata = ChunkMetadata(
                source=source,
                title=title,
                section=section,
                position=0,
                chunk_id=f"{document_id}_chunk_0",
                document_id=document_id,
                char_start=0,
                char_end=len(text),
            )
            return [(text, metadata)]

        chunks = []
        start = 0
        position = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            # Calculate character positions
            char_start = len(self.encoding.decode(tokens[:start]))
            char_end = char_start + len(chunk_text)

            metadata = ChunkMetadata(
                source=source,
                title=title,
                section=section,
                position=position,
                chunk_id=f"{document_id}_chunk_{position}",
                document_id=document_id,
                char_start=char_start,
                char_end=char_end,
            )

            chunks.append((chunk_text, metadata))

            if end == len(tokens):
                break

            # Move start by chunk_size - overlap
            start += chunk_size - overlap
            position += 1

        return chunks

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Google Gemini."""
        embeddings = []
        for text in texts:
            result = genai.embed_content(
                model=settings.embedding_model,
                content=text,
                task_type="retrieval_document",
                output_dimensionality=settings.embedding_dim,
            )
            embeddings.append(result["embedding"])
        return embeddings

    async def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        result = genai.embed_content(
            model=settings.embedding_model,
            content=query,
            task_type="retrieval_query",
            output_dimensionality=settings.embedding_dim,
        )
        return result["embedding"]

    async def process_document(
        self,
        title: str,
        text: Optional[str] = None,
        pdf_base64: Optional[str] = None,
        source: DocumentSource = DocumentSource.TEXT,
    ) -> List[DocumentChunk]:
        """Process a document: extract, chunk, and embed."""
        document_id = str(uuid.uuid4())[:8]

        # Extract text
        if source == DocumentSource.PDF and pdf_base64:
            full_text = self.extract_text_from_pdf(pdf_base64)
        elif text:
            full_text = text
        else:
            raise ValueError("Either text or pdf_base64 must be provided")

        if not full_text.strip():
            raise ValueError("Document contains no extractable text")

        # Chunk text
        chunk_data = self.chunk_text(full_text, title, document_id, source)

        # Generate embeddings
        chunk_texts = [cd[0] for cd in chunk_data]
        embeddings = await self.generate_embeddings(chunk_texts)

        # Build DocumentChunk objects
        chunks = []
        for (chunk_text, metadata), embedding in zip(chunk_data, embeddings):
            chunk = DocumentChunk(
                id=metadata.chunk_id,
                text=chunk_text,
                embedding=embedding,
                metadata=metadata,
            )
            chunks.append(chunk)

        return chunks


# Singleton instance
document_processor = DocumentProcessor()