"""
Tests for the complete RAG query pipeline.
"""
import pytest
import os

# Skip if required API keys not set
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY") or not os.getenv("QDRANT_URL") or not os.getenv("QDRANT_API_KEY"),
    reason="Required API keys not set"
)


class TestQueryPipeline:
    """Tests for the complete RAG query pipeline."""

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
        texts = [
            "The company refund policy allows customers to request a full refund within 30 days of purchase. Refunds are processed within 5-7 business days to the original payment method. Items must be in original condition with receipt.",
            "Acme Corporation remote work policy: Employees may work remotely up to 2 days per week (Tuesday and Thursday). All other days require office presence. Exceptions require manager approval.",
            "Leadership team: Jane Smith serves as Chief Executive Officer since 2021. John Doe is the Chief Technology Officer. Mary Johnson is the Chief Financial Officer.",
            "Q3 2024 Financial Results: Revenue: $2.1M (up 15% YoY). Net Income: $450K (up 22% YoY). Customer Count: 1,240 (up 8% YoY).",
        ]

        for i, text in enumerate(texts):
            embedding = [random.uniform(-1, 1) for _ in range(768)]

            metadata = ChunkMetadata(
                source=DocumentSource.TEXT,
                title="Employee Handbook",
                section=f"Section {i+1}",
                page_number=1,
                position=i,
                chunk_id=f"{test_document_id}_chunk_{i}",
                document_id=test_document_id,
                char_start=i * 200,
                char_end=(i + 1) * 200,
                chunk_index=i,
            )

            chunk = DocumentChunk(
                id=metadata.chunk_id,
                text=text,
                embedding=embedding,
                metadata=metadata,
            )
            chunks.append(chunk)

        return chunks

    @pytest.mark.asyncio
    async def test_full_pipeline_relevant_question(self, sample_chunks):
        """Test full pipeline with a relevant question."""
        from app.services.vector_store import vector_store
        from app.services.embeddings import embedding_service
        from app.services.retriever import retriever
        from app.services.reranker import reranker
        from app.services.llm import llm_service

        # Upsert test chunks
        vector_store.upsert_chunks(sample_chunks)

        doc_id = sample_chunks[0].metadata.document_id

        # Full pipeline
        retrieved_chunks, retrieval_time, count = await retriever.retrieve(
            query="What is the refund policy?",
            document_ids=[doc_id],
        )

        assert len(retrieved_chunks) > 0

        reranked_chunks, rerank_time, reranker_used = reranker.rerank(
            query="What is the refund policy?",
            chunks=retrieved_chunks,
        )

        assert len(reranked_chunks) > 0

        response = llm_service.generate_answer(
            query="What is the refund policy?",
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
            reranker_used=reranker_used,
        )

        assert response.answer is not None
        assert len(response.answer) > 0
        assert response.no_answer is False
        assert len(response.citations) > 0
        assert response.retrieval_count > 0
        assert response.reranker_used == reranker_used
        assert response.llm_model == "llama-3.3-70b-versatile"
        assert response.processing_time_ms > 0
        assert response.token_usage["total_tokens"] > 0

        # Verify citations reference actual chunks
        for citation in response.citations:
            assert citation.chunk_id in [c.chunk_id for c in reranked_chunks]
            assert citation.title == "Employee Handbook"

        # Cleanup
        vector_store.delete_document(doc_id)

    @pytest.mark.asyncio
    async def test_full_pipeline_unrelated_question(self, sample_chunks):
        """Test full pipeline with an unrelated question (no-answer)."""
        from app.services.vector_store import vector_store
        from app.services.embeddings import embedding_service
        from app.services.retriever import retriever
        from app.services.reranker import reranker
        from app.services.llm import llm_service

        vector_store.upsert_chunks(sample_chunks)

        doc_id = sample_chunks[0].metadata.document_id

        retrieved_chunks, retrieval_time, _ = await retriever.retrieve(
            query="What is the capital of Mars?",
            document_ids=[doc_id],
        )

        reranked_chunks, rerank_time, reranker_used = reranker.rerank(
            query="What is the capital of Mars?",
            chunks=retrieved_chunks,
        )

        response = llm_service.generate_answer(
            query="What is the capital of Mars?",
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
            reranker_used=reranker_used,
        )

        # Should either be no_answer or a polite refusal
        assert response.no_answer is True or "couldn't find" in response.answer.lower()

        vector_store.delete_document(doc_id)

    @pytest.mark.asyncio
    async def test_document_filter_works(self, sample_chunks):
        """Test that document_id filter restricts retrieval."""
        from app.services.vector_store import vector_store
        from app.services.retriever import retriever

        vector_store.upsert_chunks(sample_chunks)

        doc_id = sample_chunks[0].metadata.document_id

        # Search with correct document ID
        retrieved_chunks, _, _ = await retriever.retrieve(
            query="test query",
            document_ids=[doc_id],
        )
        assert len(retrieved_chunks) > 0

        # Search with different document ID
        retrieved_chunks, _, _ = await retriever.retrieve(
            query="test query",
            document_ids=["non_existent_doc"],
        )
        assert len(retrieved_chunks) == 0

        vector_store.delete_document(doc_id)

    @pytest.mark.asyncio
    async def test_empty_database_no_answer(self):
        """Test query on empty database returns no-answer."""
        from app.services.retriever import retriever
        from app.services.reranker import reranker
        from app.services.llm import llm_service

        retrieved_chunks, retrieval_time, _ = await retriever.retrieve(
            query="test query",
            document_ids=["non_existent_doc"],
        )

        assert len(retrieved_chunks) == 0

        reranked_chunks, rerank_time, _ = reranker.rerank(
            query="test query",
            chunks=retrieved_chunks,
        )

        response = llm_service.generate_answer(
            query="test query",
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
        )

        assert response.no_answer is True
        assert len(response.citations) == 0
        assert "couldn't find enough information" in response.answer.lower()