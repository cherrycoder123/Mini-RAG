"""
Custom exceptions and error handling utilities.
"""
from typing import Any, Dict, Optional
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


class MiniRAGException(Exception):
    """Base exception for Mini RAG application."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class DocumentProcessingError(MiniRAGException):
    """Exception raised during document processing."""

    pass


class EmbeddingError(MiniRAGException):
    """Exception raised during embedding generation."""

    pass


class VectorStoreError(MiniRAGException):
    """Exception raised during vector store operations."""

    pass


class RetrievalError(MiniRAGException):
    """Exception raised during retrieval."""

    pass


class RerankError(MiniRAGException):
    """Exception raised during reranking."""

    pass


class LLMError(MiniRAGException):
    """Exception raised during LLM generation."""

    pass


# HTTP Exception helpers
def http_exception(
    status_code: int,
    error: str,
    detail: Optional[str] = None,
) -> HTTPException:
    """Create standardized HTTP exception."""
    return HTTPException(
        status_code=status_code,
        detail={"error": error, "detail": detail},
    )


# Error handlers for FastAPI
async def minirag_exception_handler(request: Request, exc: MiniRAGException):
    """Handle MiniRAGException and return JSON response."""
    return JSONResponse(
        status_code=500,
        content={
            "error": exc.message,
            "detail": exc.details,
        },
    )


async def validation_exception_handler(request: Request, exc: HTTPException):
    """Handle validation errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "Validation Error", "detail": exc.detail},
    )