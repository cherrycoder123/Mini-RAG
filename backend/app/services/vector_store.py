"""
Qdrant Cloud vector store operations: upsert, search, delete.
"""
import uuid
import logging
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import settings
from app.models import DocumentChunk, ChunkMetadata, RetrievedChunk

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Exception raised during vector store operations."""
    pass


class VectorStore:
    """Handles all Qdrant Cloud operations."""

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Return a stable UUID accepted by Qdrant for a chunk ID."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def __init__(self):
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
        self.collection_name = settings.qdrant_collection_name
        self._ensure_collection()

    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        try:
            self.client.get_collection(self.collection_name)
        except UnexpectedResponse:
            try:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=settings.embedding_dim,
                        distance=Distance.COSINE,
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant collection initialization failed (%s)",
                    type(exc).__name__,
                )
        except Exception as exc:
            logger.warning(
                "Qdrant connection unavailable during initialization (%s)",
                type(exc).__name__,
            )

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Upsert document chunks into Qdrant.
        Uses upsert strategy: update if exists, insert if new.
        Uses deterministic point IDs based on chunk_id.
        """
        if not chunks:
            return 0

        points = []
        for chunk in chunks:
            if not chunk.embedding:
                raise VectorStoreError(f"Chunk {chunk.id} has no embedding")

            payload = {
                "text": chunk.text,
                "metadata": chunk.metadata.model_dump(),
            }
            point = PointStruct(
                id=self._point_id(chunk.id),
                vector=chunk.embedding,
                payload=payload,
            )
            points.append(point)

        # Upsert in batches
        batch_size = 100
        total_upserted = 0
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                )
                total_upserted += len(batch)
            except Exception as e:
                raise VectorStoreError(f"Failed to upsert batch {i//batch_size + 1}: {str(e)}")

        return total_upserted

    def search(
        self,
        query_vector: List[float],
        top_k: int = 20,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Vector search with optional document filtering.
        Returns retrieved chunks with vector scores.
        """
        # Build filter for document_ids if provided
        query_filter = None
        if document_ids:
            query_filter = Filter(
                should=[
                    FieldCondition(
                        key="metadata.document_id",
                        match=MatchValue(value=doc_id),
                    )
                    for doc_id in document_ids
                ]
            )

        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            raise VectorStoreError(f"Vector search failed: {str(e)}")

        retrieved = []
        for hit in results:
            payload = hit.payload
            metadata = ChunkMetadata(**payload["metadata"])
            retrieved.append(RetrievedChunk(
                chunk_id=metadata.chunk_id,
                document_id=metadata.document_id,
                text=payload["text"],
                metadata=metadata,
                vector_score=hit.score,
            ))

        return retrieved

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                ),
            )
            return True
        except Exception:
            return False

    def get_collection_info(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status,
            }
        except Exception as e:
            raise VectorStoreError(f"Failed to get collection info: {str(e)}")

    def health_check(self) -> bool:
        """Check Qdrant connection."""
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def count_document_chunks(self, document_id: str) -> int:
        """Count chunks for a specific document."""
        try:
            result = self.client.count(
                collection_name=self.collection_name,
                count_filter=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                ),
            )
            return result.count
        except Exception:
            return 0


# Singleton instance
vector_store = VectorStore()