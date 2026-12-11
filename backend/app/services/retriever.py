"""
Retrieval service: Top-K vector search from Qdrant.
"""
import time
from typing import List, Optional

from app.config import settings
from app.models import RetrievedChunk
from app.services.vector_store import vector_store
from app.services.embeddings import embedding_service


class RetrievalError(Exception):
    """Exception raised during retrieval."""
    pass


class Retriever:
    """Handles vector search retrieval."""

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
    ) -> tuple[List[RetrievedChunk], float, int]:
        """
        Perform vector search retrieval.
        Returns (retrieved_chunks, retrieval_time_ms, total_chunks_searched).
        """
        start = time.perf_counter()

        try:
            # Generate query embedding
            query_embedding = await embedding_service.generate_query_embedding(query)

            # Search
            k = top_k or settings.top_k_retrieval
            chunks = vector_store.search(query_embedding, top_k=k, document_ids=document_ids)

            # Get total chunks in collection (approximation)
            try:
                info = vector_store.get_collection_info()
                total_chunks_searched = info.get("points_count", len(chunks))
            except Exception:
                total_chunks_searched = len(chunks)

            elapsed_ms = (time.perf_counter() - start) * 1000
            return chunks, elapsed_ms, total_chunks_searched

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            raise RetrievalError(f"Retrieval failed: {str(e)}")


# Singleton instance
retriever = Retriever()