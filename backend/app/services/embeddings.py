"""
Embedding service: Google Gemini embeddings for documents and queries.
"""
import asyncio
import google.generativeai as genai
from typing import List
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from app.config import settings


class EmbeddingError(Exception):
    """Exception raised during embedding generation."""
    pass


class EmbeddingService:
    """Handles embedding generation using Google Gemini with retry logic."""

    @staticmethod
    def _normalize_model_name(model_name: str) -> str:
        if model_name.startswith(("models/", "tunedModels/")):
            return model_name
        return f"models/{model_name}"

    def __init__(self):
        genai.configure(api_key=settings.gemini_api_key)
        self.model = self._normalize_model_name(settings.embedding_model)
        self.dimension = settings.embedding_dim
        self._verified_dimension = None

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True
    )
    async def _embed_single(self, text: str, task_type: str) -> List[float]:
        """Generate embedding for a single text with retry logic."""
        try:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type=task_type,
                output_dimensionality=self.dimension,
            )
            embedding = result["embedding"]

            # Verify dimension on first successful call
            if self._verified_dimension is None:
                self._verified_dimension = len(embedding)
                if self._verified_dimension != self.dimension:
                    raise EmbeddingError(
                        f"Embedding dimension mismatch: expected {self.dimension}, got {self._verified_dimension}. "
                        f"Update EMBEDDING_DIMENSION in .env to {self._verified_dimension}"
                    )

            return embedding
        except Exception as e:
            if "dimension mismatch" in str(e):
                raise
            raise EmbeddingError(f"Failed to generate embedding: {str(e)}")

    async def generate_embeddings(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """
        Generate embeddings for a list of texts (document chunks) with batching.
        Uses retry logic and processes in batches to avoid rate limits.
        """
        if not texts:
            return []

        embeddings = []

        # Process in batches to handle rate limits
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = await asyncio.gather(
                *[self._embed_single(text, "retrieval_document") for text in batch],
                return_exceptions=True
            )

            for j, emb in enumerate(batch_embeddings):
                if isinstance(emb, Exception):
                    raise EmbeddingError(f"Failed to embed text at index {i+j}: {str(emb)}")
                embeddings.append(emb)

            # Small delay between batches to respect rate limits
            if i + batch_size < len(texts):
                await asyncio.sleep(0.1)

        return embeddings

    async def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for a query with retry logic."""
        return await self._embed_single(query, "retrieval_query")

    def validate_dimension(self, embedding: List[float]) -> bool:
        """Validate embedding dimension matches expected."""
        return len(embedding) == self.dimension

    def get_verified_dimension(self) -> int:
        """Get the verified dimension after first successful embedding."""
        return self._verified_dimension or self.dimension

    def get_config(self) -> dict:
        """Return embedding configuration."""
        return {
            "model": self.model,
            "dimension": self.dimension,
            "verified_dimension": self._verified_dimension,
            "provider": "Google Gemini",
        }


# Singleton instance
embedding_service = EmbeddingService()