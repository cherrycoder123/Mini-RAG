"""
Tests for LLM service.
"""
import pytest
import os
from unittest.mock import AsyncMock, patch, MagicMock

# Test with and without Groq API key
class TestLLM:
    """Tests for the LLMService."""

    @pytest.fixture
    def sample_retrieved_chunks(self):
        """Create sample retrieved chunks."""
        from app.models import RetrievedChunk, ChunkMetadata, DocumentSource

        chunks = []
        for i in range(3):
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
                text=f"Chunk {i}: The refund policy allows full refunds within 30 days of purchase.",
                metadata=metadata,
                vector_score=0.9 - (i * 0.1),
                rerank_score=0.95 - (i * 0.05),
            )
            chunks.append(chunk)

        return chunks

    @pytest.fixture
    def sample_reranked_chunks(self):
        """Create sample reranked chunks."""
        from app.models import RetrievedChunk, ChunkMetadata, DocumentSource

        chunks = []
        for i in range(3):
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
                text=f"Chunk {i}: The refund policy allows full refunds within 30 days of purchase.",
                metadata=metadata,
                vector_score=0.9 - (i * 0.1),
                rerank_score=0.95 - (i * 0.05),
            )
            chunks.append(chunk)

        return chunks

    def test_llm_initialization(self):
        """Test LLM service initializes correctly."""
        from app.services.llm import llm_service

        config = llm_service.get_config()
        assert "model" in config
        assert "provider" in config
        assert config["provider"] == "Groq"

    def test_context_is_limited_to_input_token_budget(self, sample_reranked_chunks):
        import tiktoken
        from app.services.llm import MAX_INPUT_TOKENS, SYSTEM_PROMPT, llm_service

        long_chunks = [
            chunk.model_copy(update={"text": "Policy details. " * 1000})
            for chunk in sample_reranked_chunks
        ]
        query = "Summarize the document"

        context, included_chunks = llm_service._format_context(query, long_chunks)
        prompt = SYSTEM_PROMPT.format(context_str=context)
        encoding = tiktoken.get_encoding("cl100k_base")
        input_tokens = len(encoding.encode(prompt)) + len(encoding.encode(query))

        assert input_tokens <= MAX_INPUT_TOKENS
        assert len(included_chunks) == len(long_chunks)

    def test_context_budget_keeps_later_ranked_chunks(self, sample_reranked_chunks):
        from app.services.llm import llm_service

        long_chunks = [
            sample_reranked_chunks[index % len(sample_reranked_chunks)].model_copy(
                update={"text": f"PERSON_MARKER_{index} " + "Policy details. " * 1000}
            )
            for index in range(12)
        ]

        context, included_chunks = llm_service._format_context(
            "Who are the main people mentioned?", long_chunks
        )

        assert len(included_chunks) == 12
        assert "PERSON_MARKER_9" in context

    @pytest.mark.asyncio
    async def test_generate_answer_empty_context(self):
        """Test answer generation with empty context."""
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

    @pytest.mark.asyncio
    async def test_extract_citations(self, sample_reranked_chunks):
        """Test citation extraction from answer."""
        from app.services.llm import llm_service

        answer = "The refund policy allows full refunds within 30 days [1]. Items must be in original condition [2]."
        citations = llm_service._extract_citations(answer, sample_reranked_chunks)

        assert len(citations) == 2
        assert citations[0].index == 1
        assert citations[1].index == 2
        assert citations[0].chunk_id == "doc1_chunk_0"
        assert citations[1].chunk_id == "doc1_chunk_1"

    @pytest.mark.asyncio
    async def test_calculate_cost(self):
        """Test cost calculation."""
        from app.services.llm import llm_service

        # 1M input + 1M output tokens
        cost = llm_service._calculate_cost(1_000_000, 1_000_000)
        expected = 0.59 + 0.79  # input + output per 1M
        assert abs(cost - expected) < 0.01

    @pytest.mark.skipif(
        not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your-groq-api-key",
        reason="Groq API key not set"
    )
    @pytest.mark.asyncio
    async def test_generate_answer_with_context(self, sample_retrieved_chunks, sample_reranked_chunks):
        """Test actual answer generation (requires API key)."""
        from app.services.llm import llm_service

        response = llm_service.generate_answer(
            query="What is the refund policy?",
            retrieved_chunks=sample_retrieved_chunks,
            reranked_chunks=sample_reranked_chunks,
            retrieval_time_ms=100,
            rerank_time_ms=50,
        )

        assert response.answer is not None
        assert len(response.answer) > 0
        assert response.token_usage["total_tokens"] > 0
        assert response.cost_estimate_usd >= 0
        assert response.reranker_used is True
        assert response.llm_model == "openai/gpt-oss-20b"
        assert response.no_answer is False
        assert len(response.citations) > 0
        assert len(response.reranked_chunks) == 3

    @pytest.mark.skipif(
        not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your-groq-api-key",
        reason="Groq API key not set"
    )
    @pytest.mark.asyncio
    async def test_no_answer_for_unrelated_question(self, sample_retrieved_chunks, sample_reranked_chunks):
        """Test no-answer response for unrelated question."""
        from app.services.llm import llm_service

        response = llm_service.generate_answer(
            query="What is the capital of Mars?",
            retrieved_chunks=sample_retrieved_chunks,
            reranked_chunks=sample_reranked_chunks,
            retrieval_time_ms=100,
            rerank_time_ms=50,
        )

        # Should either be no_answer or a polite refusal
        assert response.no_answer is True or "couldn't find" in response.answer.lower()