"""
FastAPI application main entry point with API routes.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.config import settings
from app.routes import health, documents, query
from app.utils.errors import minirag_exception_handler, MiniRAGException
from app.utils.rate_limiter import limiter


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print(f"Starting Mini RAG Backend on {settings.backend_host}:{settings.backend_port}")
    print(f"Qdrant Collection: {settings.qdrant_collection_name}")
    print(f"Embedding Model: {settings.embedding_model} ({settings.embedding_dim} dims)")
    print(f"Rerank Model: {settings.rerank_model}")
    print(f"LLM Model: {settings.llm_model}")
    yield
    # Shutdown
    print("Shutting down Mini RAG Backend")


app = FastAPI(
    title="Mini RAG API",
    description="Production-minded Retrieval-Augmented Generation API with Qdrant, Gemini, Cohere, and Groq",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.frontend_url,
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handlers
app.add_exception_handler(MiniRAGException, minirag_exception_handler)

# Include routers
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(query.router)


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Mini RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)