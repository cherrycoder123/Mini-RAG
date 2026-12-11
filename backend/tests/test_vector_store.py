"""
Tests for vector store (Qdrant Cloud).
"""
import pytest
import os
import uuid

# Skip if no API keys
pytestmark = pytest.mark.skipif(
    not os.getenv("QDRANT_URL") or not os.getenv("QDRANT_API_KEY"),
    reason="Qdrant credentials not set"
)


class TestVectorStore:
    """Tests for the VectorStore."""

    def test_point_id_is_valid_and_deterministic(self):
        from app.services.vector_store import VectorStore

        chunk_id = "doc123_chunk_0"
        point_id = VectorStore._point_id(chunk_id)

        assert str(uuid.UUID(point_id)) == point_id
        assert VectorStore._point_id(chunk_id) == point_id
        assert point_id != chunk_id

    @pytest.fixture
    def test_document_id(self):
        return f"test_doc_{uuid.uuid4().hex[:8]}"

    @pytest.fixture
    def sample_chunks(self, test_document_id):
        """Create sample document chunks for testing."""
        from app.models import DocumentChunk, ChunkMetadata, DocumentSource
        import random

        chunks = []
        for i in range(3):
            # Create deterministic test embeddings (768 dims)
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
                text=f"Test chunk content {i}",
                embedding=embedding,
                metadata=metadata,
            )
            chunks.append(chunk)

        return chunks

    def test_health_check(self):
        """Test Qdrant health check."""
        from app.services.vector_store import vector_store

        assert vector_store.health_check() is True

    def test_collection_exists(self):
        """Test that collection exists and has correct config."""
        from app.services.vector_store import vector_store

        info = vector_store.get_collection_info()

        assert info["name"] == "mini_rag_documents"
        assert "vectors_count" in info
        assert "points_count" in info
        assert info["status"] == "green"

    def test_upsert_chunks(self, sample_chunks):
        """Test upserting document chunks."""
        from app.services.vector_store import vector_store

        count = vector_store.upsert_chunks(sample_chunks)
        assert count == 3

        # Verify we can retrieve them
        info = vector_store.get_collection_info()
        assert info["points_count"] >= 3

    def test_search_by_vector(self, sample_chunks):
        """Test vector search."""
        from app.services.vector_store import vector_store

        # Use the first chunk's embedding as query
        query_vector = sample_chunks[0].embedding

        results = vector_store.search(query_vector, top_k=5, document_ids=[sample_chunks[0].metadata.document_id])

        assert len(results) > 0
        assert results[0].chunk_id == sample_chunks[0].metadata.chunk_id
        assert results[0].vector_score > 0.9  # Should be very similar to itself

    def test_search_without_filter(self, sample_chunks):
        """Test vector search without document filter."""
        from app.services.vector_store import vector_store

        query_vector = sample_chunks[0].embedding

        results = vector_store.search(query_vector, top_k=5)

        assert len(results) > 0

    def test_document_specific_filter(self, sample_chunks):
        """Test filtering by document ID."""
        from app.services.vector_store import vector_store

        query_vector = sample_chunks[0].embedding

        # Search with correct document ID
        results = vector_store.search(query_vector, top_k=5, document_ids=[sample_chunks[0].metadata.document_id])
        assert len(results) > 0

        # Search with different document ID - should return empty
        results = vector_store.search(query_vector, top_k=5, document_ids=["non_existent_doc"])
        assert len(results) == 0

    def test_duplicate_prevention(self, sample_chunks):
        """Test that re-upserting same chunks doesn't create duplicates."""
        from app.services.vector_store import vector_store

        # Upsert once
        count1 = vector_store.upsert_chunks(sample_chunks)
        assert count1 == 3

        # Upsert again - should update, not duplicate
        count2 = vector_store.upsert_chunks(sample_chunks)
        assert count2 == 3

        # Total points should still be 3 (not 6)
        info = vector_store.get_collection_info()
        # Note: this test might be affected by other tests, so we check count for this doc
        doc_count = vector_store.count_document_chunks(sample_chunks[0].metadata.document_id)
        assert doc_count == 3

    def test_delete_document(self, sample_chunks):
        """Test deleting a document's vectors."""
        from app.services.vector_store import vector_store

        # First upsert
        vector_store.upsert_chunks(sample_chunks)
        doc_count_before = vector_store.count_document_chunks(sample_chunks[0].metadata.document_id)
        assert doc_count_before == 3

        # Delete
        success = vector_store.delete_document(sample_chunks[0].metadata.document_id)
        assert success is True

        # Verify deleted
        doc_count_after = vector_store.count_document_chunks(sample_chunks[0].metadata.document_id)
        assert doc_count_after == 0