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
    milvus_ok = vector_store.health_check()
    return HealthResponse(
        status="healthy" if milvus_ok else "degraded",
        service="mini-rag-backend",
        milvus_connected=milvus_ok,
    )