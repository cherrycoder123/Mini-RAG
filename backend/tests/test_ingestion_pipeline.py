"""
Tests for the complete document ingestion pipeline.
"""
import pytest
import os

# Skip if required API keys not set
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY") or not os.getenv("MILVUS_URI") or not os.getenv("MILVUS_API_KEY"),
    reason="Required API keys not set"
)


class TestIngestionPipeline:
    """Tests for the complete document ingestion pipeline."""

    @pytest.mark.asyncio
    async def test_text_document_ingestion(self):
        """Test full pipeline: text -> chunk -> embed -> upsert."""
        from app.services.document_processor import document_processor
        from app.services.embeddings import embedding_service
        from app.services.vector_store import vector_store

        test_text = """
        Acme Corporation Employee Handbook

        Section 1: Remote Work Policy
        Employees may work remotely up to 2 days per week (Tuesday and Thursday).
        All other days require office presence. Exceptions require manager approval.

        Section 2: Refund Policy
        Customers may request a full refund within 30 days of purchase.
        Refunds are processed within 5-7 business days to the original payment method.
        Items must be in original condition with receipt.

        Section 3: Leadership
        Jane Smith serves as Chief Executive Officer since 2021.
        John Doe is the Chief Technology Officer.
        Mary Johnson is the Chief Financial Officer.

        Section 4: Q3 2024 Financial Results
        Revenue: $2.1M (up 15% YoY)
        Net Income: $450K (up 22% YoY)
        Customer Count: 1,240 (up 8% YoY)
        """

        # Step 1: Process document (extract, chunk)
        chunks, total_pages, proc_time = await document_processor.process_document(
            title="Employee Handbook",
            text=test_text,
        )

        assert len(chunks) > 1  # Should create multiple chunks
        assert total_pages == 1
        assert proc_time > 0

        # Step 2: Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        assert len(embeddings) == len(chunks)
        for emb in embeddings:
            assert len(emb) == embedding_service.dimension

        # Step 3: Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Step 4: Upsert to Milvus
        upserted_count = vector_store.upsert_chunks(chunks)

        assert upserted_count == len(chunks)

        # Step 5: Verify document ID and metadata
        doc_id = chunks[0].metadata.document_id
        assert doc_id is not None
        assert len(doc_id) == 8  # UUID truncated to 8 chars

        # Verify metadata in first chunk
        assert chunks[0].metadata.title == "Employee Handbook"
        assert chunks[0].metadata.source.value == "text"
        assert chunks[0].metadata.chunk_index == 0

        # Cleanup
        vector_store.delete_document(doc_id)

    @pytest.mark.asyncio
    async def test_pdf_document_ingestion(self):
        """Test PDF ingestion pipeline."""
        import base64
        import fitz

        from app.services.document_processor import document_processor
        from app.services.embeddings import embedding_service
        from app.services.vector_store import vector_store

        # Create a test PDF in memory
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test PDF Document\n\nThis is page 1 content.")
        page2 = doc.new_page()
        page2.insert_text((72, 72), "This is page 2 content with more details.")
        pdf_bytes = doc.tobytes()
        doc.close()

        pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')

        # Process PDF document
        chunks, total_pages, proc_time = await document_processor.process_document(
            title="Test PDF",
            pdf_base64=pdf_base64,
        )

        assert len(chunks) >= 1
        assert total_pages == 2
        assert proc_time > 0

        # Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Upsert
        upserted_count = vector_store.upsert_chunks(chunks)
        assert upserted_count == len(chunks)

        # Verify metadata
        doc_id = chunks[0].metadata.document_id
        assert chunks[0].metadata.source.value == "pdf"
        assert chunks[0].metadata.title == "Test PDF"

        # Cleanup
        vector_store.delete_document(doc_id)

    @pytest.mark.asyncio
    async def test_retrieval_after_ingestion(self):
        """Test that we can retrieve chunks after ingestion."""
        from app.services.document_processor import document_processor
        from app.services.embeddings import embedding_service
        from app.services.vector_store import vector_store
        from app.services.retriever import retriever

        test_text = """
        The quick brown fox jumps over the lazy dog.
        This is a test document about animals.
        Foxes are clever mammals.
        Dogs are loyal companions.
        """

        chunks, _, _ = await document_processor.process_document(
            title="Animal Test Doc",
            text=test_text,
        )

        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        vector_store.upsert_chunks(chunks)

        doc_id = chunks[0].metadata.document_id

        # Test retrieval
        retrieved_chunks, ret_time, _ = await retriever.retrieve(
            query="What animals are mentioned?",
            document_ids=[doc_id],
        )

        assert len(retrieved_chunks) > 0
        assert ret_time > 0

        # Check that we got relevant results
        found_fox = any("fox" in c.text.lower() for c in retrieved_chunks)
        found_dog = any("dog" in c.text.lower() for c in retrieved_chunks)

        # At least one should be found
        assert found_fox or found_dog

        # Cleanup
        vector_store.delete_document(doc_id)