"""Unit tests for the Milvus vector store adapter."""
from importlib import import_module

from app.models import ChunkMetadata, DocumentChunk, DocumentSource


def _sample_chunk():
    metadata = ChunkMetadata(
        source=DocumentSource.TEXT,
        title="Test document",
        position=0,
        chunk_id="doc-1_chunk_0",
        document_id='doc"1',
        char_start=0,
        char_end=20,
        chunk_index=0,
    )
    return DocumentChunk(
        id=metadata.chunk_id,
        text="Test chunk",
        embedding=[0.1, 0.2, 0.3],
        metadata=metadata,
    )


def test_upsert_search_and_delete_use_milvus_entities(monkeypatch):
    module = import_module("app.services.vector_store")

    class FakeMilvusClient:
        def __init__(self, **kwargs):
            self.created = None
            self.entities = []
            self.search_filter = None
            self.delete_filter = None

        def has_collection(self, collection_name):
            return False

        def create_collection(self, **kwargs):
            self.created = kwargs

        def load_collection(self, collection_name):
            pass

        def upsert(self, collection_name, data):
            self.entities.extend(data)
            return {"upsert_count": len(data)}

        def search(self, collection_name, data, limit, filter, output_fields):
            self.search_filter = filter
            entity = self.entities[0]
            return [[{
                "id": entity["chunk_id"],
                "distance": 0.99,
                "entity": {
                    "text": entity["text"],
                    "document_id": entity["document_id"],
                    "metadata": entity["metadata"],
                },
            }]]

        def delete(self, collection_name, filter):
            self.delete_filter = filter
            return {"delete_count": len(self.entities)}

        def query(self, collection_name, filter, output_fields, consistency_level):
            return [{"count(*)": len(self.entities)}]

        def get_collection_stats(self, collection_name):
            return {"row_count": len(self.entities)}

    monkeypatch.setattr(module, "MilvusClient", FakeMilvusClient)
    store = module.VectorStore()
    chunk = _sample_chunk()

    assert store.upsert_chunks([chunk]) == 1
    assert store.client.created["id_type"] == "string"
    assert store.client.created["metric_type"] == "COSINE"

    result = store.search(chunk.embedding, document_ids=[chunk.metadata.document_id])
    assert result[0].chunk_id == chunk.id
    assert result[0].document_id == chunk.metadata.document_id
    assert result[0].vector_score == 0.99
    assert store.client.search_filter == 'document_id in ["doc\\"1"]'

    assert store.get_collection_info()["points_count"] == 1
    assert store.count_document_chunks(chunk.metadata.document_id) == 1
    assert store.delete_document(chunk.metadata.document_id) is True
    assert store.client.delete_filter == 'document_id == "doc\\"1"'
