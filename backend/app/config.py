"""
Configuration management for Mini RAG backend.
All settings loaded from environment variables.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import AliasChoices, Field
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Milvus / Zilliz Cloud
    milvus_uri: str = Field(..., description="Milvus or Zilliz Cloud cluster URI")
    milvus_api_key: str = Field(..., description="Milvus or Zilliz Cloud API key")
    milvus_collection_name: str = Field(
        default="mini_rag_documents", description="Collection name in Milvus"
    )

    # Embeddings (Google Gemini)
    gemini_api_key: str = Field(..., description="Google Gemini API key")
    embedding_model: str = Field(
        default="models/gemini-embedding-001", description="Embedding model name"
    )
    embedding_dim: int = Field(
        default=768,
        description="Embedding dimensionality",
        validation_alias=AliasChoices("EMBEDDING_DIMENSION", "EMBEDDING_DIM"),
    )

    # Reranker (Cohere)
    cohere_api_key: str = Field(..., description="Cohere API key")
    rerank_model: str = Field(default="rerank-v3.5", description="Reranker model name")

    # LLM (Groq Cloud)
    groq_api_key: str = Field(..., description="Groq API key")
    llm_model: str = Field(default="openai/gpt-oss-20b", description="LLM model name")

    # Backend
    backend_host: str = Field(default="0.0.0.0", description="Backend host")
    backend_port: int = Field(default=8000, description="Backend port (Render sets PORT env var)")
    frontend_url: str = Field(
        default="http://localhost:3000", description="Frontend URL for CORS"
    )
    rate_limit_storage_uri: str = Field(
        default="memory://", description="Storage URI for rate-limit counters"
    )

    # Chunking
    chunk_size: int = Field(default=1000, description="Chunk size in tokens")
    chunk_overlap: int = Field(default=150, description="Chunk overlap in tokens")

    # Retrieval
    top_k_retrieval: int = Field(default=20, description="Top-K for vector retrieval")
    top_k_rerank: int = Field(default=12, description="Top-K after reranking")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Global settings instance
settings = get_settings()