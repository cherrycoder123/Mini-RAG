"""
Chunking service: token-based text splitting with overlap.
"""
import tiktoken
from typing import List, Tuple, Optional
from app.config import settings
from app.models import ChunkMetadata, DocumentSource


class ChunkingService:
    """Handles token-based text chunking with configurable overlap."""

    def __init__(self):
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap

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
        Returns list of (chunk_text, metadata).
        """
        tokens = self.encoding.encode(text)

        if len(tokens) <= self.chunk_size:
            # Single chunk
            metadata = ChunkMetadata(
                source=source,
                title=title,
                section=section,
                page_number=page_number,
                position=0,
                chunk_id=f"{document_id}_chunk_0",
                document_id=document_id,
                char_start=0,
                char_end=len(text),
                chunk_index=0,
            )
            return [(text, metadata)]

        chunks = []
        start = 0
        position = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            # Calculate character positions
            char_start = len(self.encoding.decode(tokens[:start]))
            char_end = char_start + len(chunk_text)

            metadata = ChunkMetadata(
                source=source,
                title=title,
                section=section,
                page_number=page_number,
                position=position,
                chunk_id=f"{document_id}_chunk_{position}",
                document_id=document_id,
                char_start=char_start,
                char_end=char_end,
                chunk_index=position,
            )

            chunks.append((chunk_text, metadata))

            if end == len(tokens):
                break

            # Move start by chunk_size - overlap
            start += self.chunk_size - self.chunk_overlap
            position += 1

        return chunks

    def get_config(self) -> dict:
        """Return current chunking configuration."""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "overlap_percentage": round((self.chunk_overlap / self.chunk_size) * 100, 1),
            "tokenizer": "cl100k_base",
        }


# Singleton instance
chunking_service = ChunkingService()