import pytest
from app.services.embeddings import EmbeddingService


def test_normalize_embedding_model_name():
    normalize = EmbeddingService._normalize_model_name

    assert normalize("gemini-embedding-001") == "models/gemini-embedding-001"
    assert normalize("models/gemini-embedding-001") == "models/gemini-embedding-001"
    assert normalize("tunedModels/custom-embedding") == "tunedModels/custom-embedding"


@pytest.mark.asyncio
async def test_embed_single_requests_configured_dimension(monkeypatch):
    service = EmbeddingService()
    call_args = {}

    def fake_embed_content(**kwargs):
        call_args.update(kwargs)
        return {"embedding": [0.0] * service.dimension}

    monkeypatch.setattr("app.services.embeddings.genai.embed_content", fake_embed_content)

    embedding = await service._embed_single("test text", "retrieval_document")

    assert len(embedding) == service.dimension
    assert call_args["model"] == "models/gemini-embedding-001"
    assert call_args["output_dimensionality"] == service.dimension