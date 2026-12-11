"""
Retrieval and reranking pipeline.
Implements Top-K vector search + Cohere reranking.
"""
import time
import cohere
from typing import List, Optional

from config import settings
from models import RetrievedChunk
from vector_store import vector_store
from document_processor import document_processor


class Retriever:
    """Handles retrieval and reranking pipeline."""

    def __init__(self):
        self.cohere_client = cohere.ClientV2(api_key=settings.cohere_api_key)
        self.rerank_model = settings.rerank_model

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
    ) -> tuple[List[RetrievedChunk], float]:
        """
        Perform vector search retrieval.
        Returns (retrieved_chunks, retrieval_time_ms).
        """
        start = time.perf_counter()

        # Generate query embedding
        query_embedding = document_processor.generate_query_embedding(query)

        # Search
        k = top_k or settings.top_k_retrieval
        chunks = vector_store.search(query_embedding, top_k=k, document_ids=document_ids)

        elapsed_ms = (time.perf_counter() - start) * 1000
        return chunks, elapsed_ms

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> tuple[List[RetrievedChunk], float]:
        """
        Rerank retrieved chunks using Cohere Rerank.
        Returns (reranked_chunks, rerank_time_ms).
        """
        if not chunks:
            return [], 0.0

        start = time.perf_counter()

        # Prepare documents for reranking
        documents = [chunk.text for chunk in chunks]

        # Call Cohere Rerank
        response = self.cohere_client.rerank(
            model=self.rerank_model,
            query=query,
            documents=documents,
            top_n=top_k or settings.top_k_rerank,
            return_documents=False,
        )

        # Map rerank results back to chunks
        reranked = []
        for result in response.results:
            original_chunk = chunks[result.index]
            # Create new chunk with rerank score
            reranked_chunk = RetrievedChunk(
                chunk_id=original_chunk.chunk_id,
                document_id=original_chunk.document_id,
                text=original_chunk.text,
                metadata=original_chunk.metadata,
                vector_score=original_chunk.vector_score,
                rerank_score=result.relevance_score,
            )
            reranked.append(reranked_chunk)

        elapsed_ms = (time.perf_counter() - start) * 1000
        return reranked, elapsed_ms

    def retrieve_and_rerank(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
    ) -> tuple[List[RetrievedChunk], List[RetrievedChunk], float, float]:
        """
        Full pipeline: retrieve -> rerank.
        Returns (retrieved, reranked, retrieval_time_ms, rerank_time_ms).
        """
        # Retrieve
        retrieved, retrieval_time = self.retrieve(query, document_ids=document_ids)

        # Rerank
        reranked, rerank_time = self.rerank(query, retrieved)

        return retrieved, reranked, retrieval_time, rerank_time


# Singleton instance
retriever = Retriever()