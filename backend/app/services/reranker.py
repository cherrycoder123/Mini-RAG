"""
Reranker service: Cohere reranking for retrieved chunks with fallback.
"""
import time
import cohere
from typing import List, Optional

from app.config import settings
from app.models import RetrievedChunk


class RerankerError(Exception):
    """Exception raised during reranking."""
    pass


class Reranker:
    """Handles reranking of retrieved chunks using Cohere with fallback."""

    def __init__(self):
        self.model = settings.rerank_model
        self.top_k = settings.top_k_rerank
        self._client = None
        self._available = False
        self._initialize_client()

    def _initialize_client(self):
        """Initialize Cohere client if API key is available."""
        try:
            if settings.cohere_api_key and settings.cohere_api_key != "your-cohere-api-key":
                self._client = cohere.ClientV2(api_key=settings.cohere_api_key)
                self._available = True
            else:
                self._available = False
        except Exception:
            self._available = False

    def is_available(self) -> bool:
        """Check if reranker is available."""
        return self._available

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> tuple[List[RetrievedChunk], float, bool]:
        """
        Rerank retrieved chunks using Cohere Rerank.
        Returns (reranked_chunks, rerank_time_ms, reranker_used).
        If reranker unavailable, returns original chunks sorted by vector_score.
        """
        if not chunks:
            return [], 0.0, False

        k = top_k or self.top_k
        start = time.perf_counter()

        # If reranker not available, return original chunks sorted by vector_score (descending)
        if not self._available or self._client is None:
            sorted_chunks = sorted(chunks, key=lambda c: c.vector_score, reverse=True)[:k]
            elapsed_ms = (time.perf_counter() - start) * 1000
            return sorted_chunks, elapsed_ms, False

        try:
            # Prepare documents for reranking
            documents = [chunk.text for chunk in chunks]

            # Call Cohere Rerank
            response = self._client.rerank(
                model=self.model,
                query=query,
                documents=documents,
                top_n=min(k, len(documents)),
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
            return reranked, elapsed_ms, True

        except Exception as e:
            # On error, fall back to vector_score sorting
            sorted_chunks = sorted(chunks, key=lambda c: c.vector_score, reverse=True)[:k]
            elapsed_ms = (time.perf_counter() - start) * 1000
            return sorted_chunks, elapsed_ms, False

    def get_config(self) -> dict:
        """Return reranker configuration."""
        return {
            "model": self.model,
            "provider": "Cohere" if self._available else "None (fallback to vector score)",
            "top_k_rerank": self.top_k,
            "available": self._available,
        }


# Singleton instance
reranker = Reranker()