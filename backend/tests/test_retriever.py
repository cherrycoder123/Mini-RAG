"""
Tests for retrieval service.
"""
import pytest
import os

# Skip if no API keys
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY") or not os.getenv("MILVUS_URI") or not os.getenv("MILVUS_API_KEY"),
    reason="Required API keys not set"
)


class TestRetriever:
    """Tests for the Retriever."""

    @pytest.fixture
    def test_document_id(self):
        import uuid
        return f"test_doc_{uuid.uuid4().hex[:8]}"

    @pytest.fixture
    def sample_chunks(self, test_document_id):
        """Create sample document chunks for testing."""
        from app.models import DocumentChunk, ChunkMetadata, DocumentSource
        import random

        chunks = []
        for i in range(5):
            embedding = [random.uniform(-1, 1) for _ in range(768)]

            metadata = ChunkMetadata(
                source=DocumentSource.TEXT,
                title="Test Document",
                section="Test Section",
                page_number=1,
                position=i,
                chunk_id=f"{test_document_id}_chunk_{i}",
                document_id=test_document_id,
                char_start=i * 100,
                char_end=(i + 1) * 100,
                chunk_index=i,
            )

            chunk = DocumentChunk(
                id=metadata.chunk_id,
                text=f"Test chunk content about topic {i}: This document discusses various topics including refunds, policies, and leadership.",
                embedding=embedding,
                metadata=metadata,
            )
            chunks.append(chunk)

        return chunks

    @pytest.mark.asyncio
    async def test_retrieve_basic(self, sample_chunks):
        """Test basic vector retrieval."""
        from app.services.vector_store import vector_store
        from app.services.embeddings import embedding_service
        from app.services.retriever import retriever

        # Upsert test chunks
        vector_store.upsert_chunks(sample_chunks)

        # Retrieve
        retrieved_chunks, retrieval_time, count = await retriever.retrieve(
            query="What is the refund policy?",
            document_ids=[sample_chunks[0].metadata.document_id],
        )

        assert len(retrieved_chunks) > 0
        assert retrieval_time > 0
        assert count >= len(retrieved_chunks)

    @pytest.mark.asyncio
    async def test_retrieve_with_filter(self, sample_chunks):
        """Test retrieval with document filter."""
        from app.services.vector_store import vector_store
        from app.services.embeddings import embedding_service
        from app.services.retriever import retriever

        vector_store.upsert_chunks(sample_chunks)

        # Search with correct document ID
        retrieved_chunks, _, _ = await retriever.retrieve(
            query="test query",
            document_ids=[sample_chunks[0].metadata.document_id],
        )
        assert len(retrieved_chunks) > 0

        # Search with different document ID - should return empty
        retrieved_chunks, _, _ = await retriever.retrieve(
            query="test query",
            document_ids=["non_existent_doc"],
        )
        assert len(retrieved_chunks) == 0

    @pytest.mark.asyncio
    async def test_retrieve_empty_database(self):
        """Test retrieval from empty database."""
        from app.services.retriever import retriever

        retrieved_chunks, retrieval_time, count = await retriever.retrieve(
            query="test query",
            document_ids=["non_existent_doc"],
        )

        assert len(retrieved_chunks) == 0
        assert retrieval_time > 0

    @pytest.mark.asyncio
    async def test_retrieve_top_k(self, sample_chunks):
        """Test top-k parameter."""
        from app.services.vector_store import vector_store
        from app.services.retriever import retriever

        vector_store.upsert_chunks(sample_chunks)

        # Request only 2 results
        retrieved_chunks, _, _ = await retriever.retrieve(
            query="test query",
            document_ids=[sample_chunks[0].metadata.document_id],
            top_k=2,
        )

        assert len(retrieved_chunks) <= 2


# Cleanup fixture
@pytest.fixture(autouse=True)
def cleanup():
    yield
    # Cleanup would go here if needed