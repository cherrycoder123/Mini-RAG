"""
Qdrant vector store operations: upsert, search, delete.
"""
import uuid
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest,
)
from qdrant_client.http.exceptions import UnexpectedResponse

from config import settings
from models import DocumentChunk, ChunkMetadata, RetrievedChunk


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
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_dim,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Upsert document chunks into Qdrant.
        Uses upsert strategy: update if exists, insert if new.
        """
        points = []
        for chunk in chunks:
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
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )

        return len(points)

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

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        )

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
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status,
        }

    def health_check(self) -> bool:
        """Check Qdrant connection."""
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False


# Singleton instance
vector_store = VectorStore()