"""Startup behavior tests for the Milvus vector store."""
from importlib import import_module


def test_vector_store_defers_milvus_connection_until_first_operation(monkeypatch):
    vector_store_module = import_module("app.services.vector_store")
    calls = []

    class FakeMilvusClient:
        def __init__(self, **kwargs):
            calls.append(("client_init",))

        def has_collection(self, collection_name):
            calls.append(("has_collection", collection_name))
            return True

        def load_collection(self, collection_name):
            calls.append(("load_collection", collection_name))

    monkeypatch.setattr(vector_store_module, "MilvusClient", FakeMilvusClient)

    store = vector_store_module.VectorStore()
    assert calls == []

    store._ensure_collection()
    store._ensure_collection()
    assert calls == [
        ("client_init",),
        ("has_collection", store.collection_name),
        ("load_collection", store.collection_name),
    ]
