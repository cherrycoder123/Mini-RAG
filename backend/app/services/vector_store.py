"""Milvus vector store operations: upsert, search, and delete."""
import json
from threading import Lock
from typing import List, Optional, Dict, Any
from pymilvus import MilvusClient

from app.config import settings
from app.models import DocumentChunk, ChunkMetadata, RetrievedChunk


class VectorStoreError(Exception):
    """Exception raised during vector store operations."""
    pass


class VectorStore:
    """Handles all Milvus and Zilliz Cloud operations."""

    def __init__(self):
        self._client: Optional[MilvusClient] = None
        self.collection_name = settings.milvus_collection_name
        self._collection_initialized = False
        self._collection_lock = Lock()

    @property
    def client(self) -> MilvusClient:
        if self._client is None:
            self._client = MilvusClient(
                uri=settings.milvus_uri,
                token=settings.milvus_api_key,
            )
        return self._client

    def _ensure_collection(self):
        """Create and load the collection on first vector operation."""
        if self._collection_initialized:
            return

        with self._collection_lock:
            if self._collection_initialized:
                return

            try:
                if not self.client.has_collection(self.collection_name):
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        dimension=settings.embedding_dim,
                        primary_field_name="chunk_id",
                        id_type="string",
                        vector_field_name="embedding",
                        metric_type="COSINE",
                        max_length=512,
                    )
                self.client.load_collection(self.collection_name)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to initialize Milvus collection {self.collection_name}"
                ) from exc

            self._collection_initialized = True

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Upsert document chunks into Milvus.
        Uses upsert strategy: update if exists, insert if new.
        Chunk IDs are the collection's string primary keys.
        """
        if not chunks:
            return 0

        self._ensure_collection()
        entities = []
        for chunk in chunks:
            if not chunk.embedding:
                raise VectorStoreError(f"Chunk {chunk.id} has no embedding")

            entities.append({
                "chunk_id": chunk.id,
                "embedding": chunk.embedding,
                "text": chunk.text,
                "document_id": chunk.metadata.document_id,
                "metadata": chunk.metadata.model_dump(mode="json"),
            })

        # Upsert in batches
        batch_size = 100
        total_upserted = 0
        for i in range(0, len(entities), batch_size):
            batch = entities[i:i + batch_size]
            try:
                result = self.client.upsert(
                    collection_name=self.collection_name,
                    data=batch,
                )
                total_upserted += int(result.get("upsert_count", len(batch)))
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to upsert Milvus batch {i // batch_size + 1}"
                ) from exc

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
        self._ensure_collection()

        filter_expression = ""
        if document_ids:
            filter_expression = (
                "document_id in [" + ", ".join(json.dumps(doc_id) for doc_id in document_ids) + "]"
            )

        try:
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                filter=filter_expression,
                output_fields=["text", "document_id", "metadata"],
            )
        except Exception as exc:
            raise VectorStoreError("Milvus vector search failed") from exc

        retrieved = []
        for hit in results[0]:
            entity = hit["entity"]
            metadata = ChunkMetadata.model_validate(entity["metadata"])
            retrieved.append(
                RetrievedChunk(
                    chunk_id=hit["id"],
                    document_id=entity["document_id"],
                    text=entity["text"],
                    metadata=metadata,
                    vector_score=float(hit["distance"]),
                )
            )

        return retrieved

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        try:
            self._ensure_collection()
            self.client.delete(
                collection_name=self.collection_name,
                filter=f"document_id == {json.dumps(document_id)}",
            )
            return True
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete document {document_id} from Milvus"
            ) from exc

    def get_collection_info(self) -> Dict[str, Any]:
        """Get collection statistics."""
        self._ensure_collection()
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            count = int(stats.get("row_count", 0))
            return {
                "name": self.collection_name,
                "vectors_count": count,
                "points_count": count,
                "status": "loaded",
            }
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to get Milvus collection info for {self.collection_name}"
            ) from exc

    def health_check(self) -> bool:
        """Check Milvus connectivity and authentication."""
        try:
            self.client.list_collections()
            return True
        except Exception:
            return False

    def count_document_chunks(self, document_id: str) -> int:
        """Count vectors belonging to a document."""
        self._ensure_collection()
        try:
            result = self.client.query(
                collection_name=self.collection_name,
                filter=f"document_id == {json.dumps(document_id)}",
                output_fields=["count(*)"],
                consistency_level="Strong",
            )
            return int(result[0]["count(*)"]) if result else 0
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count Milvus chunks for document {document_id}"
            ) from exc


# Singleton instance
vector_store = VectorStore()