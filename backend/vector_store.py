"""Milvus vector store operations for the legacy backend entry point."""
import json
from threading import Lock
from typing import Any, Dict, List, Optional

from pymilvus import MilvusClient

from config import settings
from models import ChunkMetadata, DocumentChunk, RetrievedChunk


class VectorStore:
    """Handles Milvus and Zilliz Cloud operations."""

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
        if self._collection_initialized:
            return

        with self._collection_lock:
            if self._collection_initialized:
                return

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
            self._collection_initialized = True

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0

        self._ensure_collection()
        entities = [
            {
                "chunk_id": chunk.id,
                "embedding": chunk.embedding,
                "text": chunk.text,
                "document_id": chunk.metadata.document_id,
                "metadata": chunk.metadata.model_dump(mode="json"),
            }
            for chunk in chunks
        ]
        result = self.client.upsert(
            collection_name=self.collection_name,
            data=entities,
        )
        return int(result.get("upsert_count", len(entities)))

    def search(
        self,
        query_vector: List[float],
        top_k: int = 20,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        self._ensure_collection()
        filter_expression = ""
        if document_ids:
            filter_expression = (
                "document_id in ["
                + ", ".join(json.dumps(document_id) for document_id in document_ids)
                + "]"
            )

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            limit=top_k,
            filter=filter_expression,
            output_fields=["text", "document_id", "metadata"],
        )
        return [
            RetrievedChunk(
                chunk_id=hit["id"],
                document_id=hit["entity"]["document_id"],
                text=hit["entity"]["text"],
                metadata=ChunkMetadata(**hit["entity"]["metadata"]),
                vector_score=float(hit["distance"]),
            )
            for hit in results[0]
        ]

    def delete_document(self, document_id: str) -> bool:
        try:
            self._ensure_collection()
            self.client.delete(
                collection_name=self.collection_name,
                filter=f"document_id == {json.dumps(document_id)}",
            )
            return True
        except Exception:
            return False

    def get_collection_info(self) -> Dict[str, Any]:
        self._ensure_collection()
        stats = self.client.get_collection_stats(self.collection_name)
        count = int(stats.get("row_count", 0))
        return {
            "name": self.collection_name,
            "vectors_count": count,
            "points_count": count,
            "status": "loaded",
        }

    def health_check(self) -> bool:
        try:
            self.client.list_collections()
            return True
        except Exception:
            return False


vector_store = VectorStore()
