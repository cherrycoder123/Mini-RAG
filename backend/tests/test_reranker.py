"""
Tests for reranker service.
"""
import pytest
import os
from unittest.mock import AsyncMock, patch, MagicMock

# Test with and without Cohere API key
class TestReranker:
    """Tests for the Reranker."""

    def test_reranker_initializes_with_cohere_client(self, monkeypatch):
        from app.services.reranker import Reranker

        monkeypatch.setattr("app.services.reranker.settings.cohere_api_key", "test-key")
        monkeypatch.setattr("app.services.reranker.cohere.Client", lambda **kwargs: object())

        instance = Reranker()

        assert instance.is_available() is True

    @pytest.fixture
    def sample_chunks(self):
        """Create sample retrieved chunks for testing."""
        from app.models import RetrievedChunk, ChunkMetadata, DocumentSource

        chunks = []
        for i in range(5):
            metadata = ChunkMetadata(
                source=DocumentSource.TEXT,
                title="Test Document",
                section="Test Section",
                page_number=1,
                position=i,
                chunk_id=f"doc1_chunk_{i}",
                document_id="doc1",
                char_start=i * 100,
                char_end=(i + 1) * 100,
                chunk_index=i,
            )

            chunk = RetrievedChunk(
                chunk_id=metadata.chunk_id,
                document_id=metadata.document_id,
                text=f"Chunk {i}: This is content about topic {i}. Refund policy is 30 days.",
                metadata=metadata,
                vector_score=0.9 - (i * 0.1),  # Decreasing scores
                rerank_score=None,
            )
            chunks.append(chunk)

        return chunks

    def test_reranker_initialization(self):
        """Test reranker initializes correctly."""
        from app.services.reranker import reranker

        config = reranker.get_config()
        assert "model" in config
        assert "provider" in config
        assert "top_k_rerank" in config
        assert "available" in config

    def test_rerank_empty_chunks(self):
        """Test reranking empty chunk list."""
        from app.services.reranker import reranker

        reranked, time_ms, used = reranker.rerank("test query", [])

        assert reranked == []
        assert time_ms == 0.0
        assert used is False

    def test_rerank_fallback_sorting(self, sample_chunks):
        """Test fallback to vector_score sorting when reranker unavailable."""
        from app.services.reranker import reranker

        # Force unavailable
        reranker._available = False
        reranker._client = None

        reranked, time_ms, used = reranker.rerank("test query", sample_chunks)

        assert used is False
        # Should be sorted by vector_score descending
        scores = [c.vector_score for c in reranked]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_top_k(self, sample_chunks):
        """Test top_k parameter limits results."""
        from app.services.reranker import reranker

        # Force unavailable for deterministic test
        reranker._available = False
        reranker._client = None

        reranked, _, _ = reranker.rerank("test query", sample_chunks, top_k=3)

        assert len(reranked) == 3

    @pytest.mark.skipif(
        not os.getenv("COHERE_API_KEY") or os.getenv("COHERE_API_KEY") == "your-cohere-api-key",
        reason="Cohere API key not set"
    )
    def test_rerank_with_cohere(self, sample_chunks):
        """Test actual Cohere reranking (requires API key)."""
        from app.services.reranker import reranker

        reranked, time_ms, used = reranker.rerank("What is the refund policy?", sample_chunks)

        assert len(reranked) > 0
        assert time_ms > 0
        assert used is True
        # All reranked chunks should have rerank_score
        for chunk in reranked:
            assert chunk.rerank_score is not None
            assert 0 <= chunk.rerank_score <= 1