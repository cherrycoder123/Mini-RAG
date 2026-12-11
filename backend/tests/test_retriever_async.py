from unittest.mock import AsyncMock, Mock

import pytest


@pytest.mark.asyncio
async def test_retrieve_awaits_query_embedding(monkeypatch):
    from app.services.embeddings import embedding_service
    from app.services.retriever import retriever
    from app.services.vector_store import vector_store

    embedding = [0.25, 0.5]
    embed_query = AsyncMock(return_value=embedding)
    search = Mock(return_value=[])
    collection_info = Mock(return_value={"points_count": 0})
    monkeypatch.setattr(embedding_service, "generate_query_embedding", embed_query)
    monkeypatch.setattr(vector_store, "search", search)
    monkeypatch.setattr(vector_store, "get_collection_info", collection_info)

    chunks, _, count = await retriever.retrieve("test query")

    embed_query.assert_awaited_once_with("test query")
    search.assert_called_once_with(
        embedding,
        top_k=20,
        document_ids=None,
    )
    assert chunks == []
    assert count == 0