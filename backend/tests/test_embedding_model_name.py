from app.services.embeddings import EmbeddingService


def test_normalize_embedding_model_name():
    normalize = EmbeddingService._normalize_model_name

    assert normalize("gemini-embedding-exp-03-07") == "models/gemini-embedding-exp-03-07"
    assert normalize("models/gemini-embedding-001") == "models/gemini-embedding-001"
    assert normalize("tunedModels/custom-embedding") == "tunedModels/custom-embedding"