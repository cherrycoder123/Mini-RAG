"""
Tests for embedding service.
"""
import pytest
import os
from unittest.mock import AsyncMock, patch, MagicMock

# Skip if no API key
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set"
)


class TestEmbeddings:
    """Tests for the EmbeddingService."""

    @pytest.mark.asyncio
    async def test_generate_query_embedding(self):
        """Test generating a query embedding."""
        from app.services.embeddings import embedding_service

        embedding = await embedding_service.generate_query_embedding("test query")

        assert isinstance(embedding, list)
        assert len(embedding) == embedding_service.dimension
        assert all(isinstance(x, float) for x in embedding)

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch(self):
        """Test generating embeddings for multiple texts."""
        from app.services.embeddings import embedding_service

        texts = ["First test document", "Second test document", "Third test document"]
        embeddings = await embedding_service.generate_embeddings(texts)

        assert len(embeddings) == 3
        for emb in embeddings:
            assert isinstance(emb, list)
            assert len(emb) == embedding_service.dimension

    @pytest.mark.asyncio
    async def test_dimension_validation(self):
        """Test embedding dimension validation."""
        from app.services.embeddings import embedding_service

        # Valid dimension
        valid_emb = [0.1] * embedding_service.dimension
        assert embedding_service.validate_dimension(valid_emb)

        # Invalid dimension
        invalid_emb = [0.1] * (embedding_service.dimension + 1)
        assert not embedding_service.validate_dimension(invalid_emb)

    def test_get_config(self):
        """Test getting embedding configuration."""
        from app.services.embeddings import embedding_service

        config = embedding_service.get_config()

        assert config["provider"] == "Google Gemini"
        assert config["model"] == "models/gemini-embedding-exp-03-07"
        assert config["dimension"] == 768