"""
Tests for chunking service.
"""
import pytest
from app.services.chunking import chunking_service
from app.models import DocumentSource


class TestChunking:
    """Tests for the ChunkingService."""

    def test_single_chunk(self):
        """Test chunking when text fits in single chunk."""
        text = "This is a short text."
        chunks = chunking_service.chunk_text(
            text=text,
            title="Test Doc",
            document_id="doc1",
            source=DocumentSource.TEXT,
        )
        assert len(chunks) == 1
        assert chunks[0][0] == text
        assert chunks[0][1].chunk_index == 0
        assert chunks[0][1].chunk_id == "doc1_chunk_0"

    def test_multiple_chunks(self):
        """Test chunking with multiple chunks."""
        # Create text longer than chunk_size
        text = " ".join(["word"] * 1500)  # ~1500 tokens
        chunks = chunking_service.chunk_text(
            text=text,
            title="Test Doc",
            document_id="doc1",
            source=DocumentSource.TEXT,
        )
        assert len(chunks) >= 2
        # Check overlap - next chunk should start before previous ends
        # We can't easily verify exact token overlap, but we can check chunk_index increments
        for i, (_, meta) in enumerate(chunks):
            assert meta.chunk_index == i
            assert meta.chunk_id == f"doc1_chunk_{i}"

    def test_chunk_metadata_preserved(self):
        """Test that metadata is properly preserved in chunks."""
        text = "Test content for metadata."
        chunks = chunking_service.chunk_text(
            text=text,
            title="Metadata Test",
            document_id="doc_meta",
            source=DocumentSource.PDF,
            page_number=5,
            section="Introduction",
        )
        assert len(chunks) == 1
        _, meta = chunks[0]
        assert meta.title == "Metadata Test"
        assert meta.source == DocumentSource.PDF
        assert meta.page_number == 5
        assert meta.section == "Introduction"
        assert meta.document_id == "doc_meta"

    def test_config(self):
        """Test chunking configuration."""
        config = chunking_service.get_config()
        assert config["chunk_size"] == 1000
        assert config["chunk_overlap"] == 150
        assert config["overlap_percentage"] == 15.0
        assert config["tokenizer"] == "cl100k_base"