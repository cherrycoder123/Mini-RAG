"""
Health check routes.
"""
from fastapi import APIRouter, Depends
from app.config import settings
from app.services.vector_store import vector_store
from app.models import HealthResponse

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint to verify system status."""
    qdrant_ok = vector_store.health_check()
    return HealthResponse(
        status="healthy" if qdrant_ok else "degraded",
        service="mini-rag-backend",
        qdrant_connected=qdrant_ok,
    )