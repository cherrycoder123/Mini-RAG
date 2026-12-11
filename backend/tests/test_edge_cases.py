"""
Edge case unit tests (mocked).
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


class TestEdgeCases:
    """Unit tests for edge cases (mocked external services)."""

    @pytest.mark.asyncio
    async def test_document_processor_empty_text(self):
        """Test document processor rejects empty text."""
        from app.services.document_processor import document_processor
        from app.models import DocumentSource

        with pytest.raises(ValueError, match="Either text or pdf_base64 must be provided"):
            await document_processor.process_document(
                title="Empty",
                text="",
                source=DocumentSource.TEXT,
            )

    @pytest.mark.asyncio
    async def test_document_processor_no_text_no_pdf(self):
        """Test document processor requires text or pdf."""
        from app.services.document_processor import document_processor
        from app.models import DocumentSource

        with pytest.raises(ValueError, match="Either text or pdf_base64 must be provided"):
            await document_processor.process_document(
                title="No Content",
                source=DocumentSource.TEXT,
            )

    @pytest.mark.asyncio
    async def test_chunking_single_chunk(self):
        """Test chunking produces single chunk for short text."""
        from app.services.chunking import chunking_service
        from app.models import DocumentSource

        text = "Short text."
        chunks = chunking_service.chunk_text(
            text=text,
            title="Test",
            document_id="doc1",
            source=DocumentSource.TEXT,
        )
        assert len(chunks) == 1
        assert chunks[0][0] == text

    @pytest.mark.asyncio
    async def test_chunking_multiple_chunks(self):
        """Test chunking produces multiple chunks for long text."""
        from app.services.chunking import chunking_service
        from app.models import DocumentSource

        text = "word " * 1500  # ~1500 tokens
        chunks = chunking_service.chunk_text(
            text=text,
            title="Test",
            document_id="doc1",
            source=DocumentSource.TEXT,
        )
        assert len(chunks) >= 2
        # Verify overlap - each chunk should have some content
        for chunk_text, meta in chunks:
            assert len(chunk_text) > 0
            assert meta.chunk_index >= 0

    def test_vector_store_health_check(self, monkeypatch):
        """Test an unavailable vector store reports an unhealthy status."""
        from app.services import vector_store as vector_store_module

        class UnavailableMilvusClient:
            def list_collections(self):
                raise RuntimeError("Milvus unavailable")

        monkeypatch.setattr(
            vector_store_module.vector_store,
            "_client",
            UnavailableMilvusClient(),
        )
        assert vector_store_module.vector_store.health_check() is False

    @pytest.mark.asyncio
    async def test_reranker_empty_chunks(self):
        """Test reranker handles empty chunks."""
        from app.services.reranker import reranker

        reranked, time_ms, used = reranker.rerank("query", [])
        assert reranked == []
        assert time_ms == 0.0
        assert used is False

    @pytest.mark.asyncio
    async def test_reranker_fallback(self):
        """Test reranker falls back to vector score sorting."""
        from app.services.reranker import reranker
        from app.models import RetrievedChunk, ChunkMetadata, DocumentSource

        # Create test chunks with known vector scores
        chunks = []
        for i in range(3):
            metadata = ChunkMetadata(
                source=DocumentSource.TEXT,
                title="Test",
                section=None,
                page_number=None,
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
                text=f"Chunk {i}",
                metadata=metadata,
                vector_score=0.9 - (i * 0.1),
                rerank_score=None,
            )
            chunks.append(chunk)

        # Force unavailable
        reranker._available = False
        reranker._client = None

        reranked, _, used = reranker.rerank("query", chunks)
        assert used is False
        # Should be sorted by vector_score descending
        scores = [c.vector_score for c in reranked]
        assert scores == sorted(scores, reverse=True)

        # Restore
        reranker._initialize_client()

    @pytest.mark.asyncio
    async def test_llm_empty_context(self):
        """Test LLM returns no-answer for empty context."""
        from app.services.llm import llm_service

        response = llm_service.generate_answer(
            query="test query",
            retrieved_chunks=[],
            reranked_chunks=[],
            retrieval_time_ms=100,
            rerank_time_ms=50,
        )

        assert response.no_answer is True
        assert "couldn't find enough information" in response.answer.lower()
        assert len(response.citations) == 0
        assert response.reranker_used is True

    def test_embedding_dimension_validation(self):
        """Test embedding dimension validation."""
        from app.services.embeddings import embedding_service

        valid = [0.1] * 768
        invalid = [0.1] * 767

        assert embedding_service.validate_dimension(valid) is True
        assert embedding_service.validate_dimension(invalid) is False

    def test_citation_extraction(self):
        """Test citation extraction from answer."""
        from app.services.llm import llm_service
        from app.models import RetrievedChunk, ChunkMetadata, DocumentSource

        chunks = []
        for i in range(3):
            metadata = ChunkMetadata(
                source=DocumentSource.TEXT,
                title=f"Doc {i}",
                section=None,
                page_number=None,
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
                text=f"Chunk {i}",
                metadata=metadata,
                vector_score=0.9,
                rerank_score=0.95,
            )
            chunks.append(chunk)

        answer = "The answer cites source 1 [1] and source 2 [2]."
        citations = llm_service._extract_citations(answer, chunks)

        assert len(citations) == 2
        assert citations[0].index == 1
        assert citations[1].index == 2
        assert citations[0].chunk_id == "doc1_chunk_0"
        assert citations[1].chunk_id == "doc1_chunk_1"