"""
Tests for document processor.
"""
import pytest
import base64
from app.services.document_processor import document_processor
from app.models import DocumentSource


class TestDocumentProcessor:
    """Tests for the DocumentProcessor."""

    @pytest.mark.asyncio
    async def test_process_text_document(self):
        """Test processing a plain text document."""
        text = "This is a test document with some content."
        chunks, total_pages, proc_time = await document_processor.process_document(
            title="Test Document",
            text=text,
            source=DocumentSource.TEXT,
        )
        assert len(chunks) >= 1
        assert total_pages == 1
        assert proc_time > 0
        assert chunks[0].metadata.title == "Test Document"
        assert chunks[0].metadata.source == DocumentSource.TEXT

    @pytest.mark.asyncio
    async def test_empty_text_raises(self):
        """Test that empty text raises an error."""
        with pytest.raises(ValueError, match="Either text or pdf_base64 must be provided"):
            await document_processor.process_document(
                title="Empty",
                text="",
                source=DocumentSource.TEXT,
            )

    @pytest.mark.asyncio
    async def test_chunk_id_format(self):
        """Test that chunk IDs follow the expected format."""
        text = " ".join(["word"] * 2500)  # Multiple chunks
        chunks, _, _ = await document_processor.process_document(
            title="Multi Chunk Doc",
            text=text,
            source=DocumentSource.TEXT,
        )
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_id == f"{chunk.metadata.document_id}_chunk_{i}"
            assert chunk.metadata.chunk_index == i

    @pytest.mark.asyncio
    async def test_pdf_extraction(self):
        """Test PDF text extraction with a simple PDF."""
        # Create a minimal PDF in memory
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test PDF content\nPage 1")
        page2 = doc.new_page()
        page2.insert_text((72, 72), "Page 2 content")
        pdf_bytes = doc.tobytes()
        doc.close()

        pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')

        chunks, total_pages, _ = await document_processor.process_document(
            title="Test PDF",
            pdf_base64=pdf_base64,
            source=DocumentSource.PDF,
        )
        assert total_pages == 2
        assert len(chunks) >= 1
        assert chunks[0].metadata.source == DocumentSource.PDF