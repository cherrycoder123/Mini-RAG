"""Startup behavior tests for the Qdrant vector store."""
from importlib import import_module


def test_vector_store_defers_qdrant_connection_until_first_operation(monkeypatch):
    vector_store_module = import_module("app.services.vector_store")
    calls = []

    class FakeQdrantClient:
        def __init__(self, **kwargs):
            pass

        def get_collection(self, collection_name):
            calls.append(collection_name)

    monkeypatch.setattr(vector_store_module, "QdrantClient", FakeQdrantClient)

    store = vector_store_module.VectorStore()
    assert calls == []

    store._ensure_collection()
    store._ensure_collection()
    assert calls == [store.collection_name]
