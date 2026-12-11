"""
FastAPI application main entry point with API routes.
"""
import time
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List

from config import settings
from models import (
    UploadDocumentRequest,
    UploadPDFRequest,
    DocumentResponse,
    QuestionRequest,
    AnswerResponse,
    HealthResponse,
    ErrorResponse,
    RetrievalResponse,
    RerankResponse,
)
from document_processor import document_processor
from vector_store import vector_store
from retriever import retriever
from rag_generator import rag_generator


app = FastAPI(
    title="Mini RAG API",
    description="Production-minded Retrieval-Augmented Generation API with Qdrant, Gemini, Cohere, and Groq",
    version="1.0.0",
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows requests from Vercel frontend / localhost
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint to verify system status."""
    qdrant_ok = vector_store.health_check()
    return HealthResponse(
        status="healthy" if qdrant_ok else "degraded",
        version="1.0.0",
        qdrant_connected=qdrant_ok,
    )


@app.post("/api/documents/text", response_model=DocumentResponse, tags=["Ingestion"])
async def upload_text_document(request: UploadDocumentRequest):
    """Upload and process a plain text document."""
    try:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Document text cannot be empty")

        chunks = await document_processor.process_document(
            title=request.title,
            text=request.text,
            source=request.source,
        )

        upserted_count = vector_store.upsert_chunks(chunks)

        return DocumentResponse(
            document_id=chunks[0].metadata.document_id,
            title=request.title,
            chunks_created=upserted_count,
            status="success",
            message=f"Successfully processed document into {upserted_count} chunks and upserted to Qdrant Cloud.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/documents/pdf", response_model=DocumentResponse, tags=["Ingestion"])
async def upload_pdf_document(request: UploadPDFRequest):
    """Upload and process a base64 encoded PDF document."""
    try:
        chunks = await document_processor.process_document(
            title=request.title,
            pdf_base64=request.file_base64,
            source=request.source,
        )

        upserted_count = vector_store.upsert_chunks(chunks)

        return DocumentResponse(
            document_id=chunks[0].metadata.document_id,
            title=request.title,
            chunks_created=upserted_count,
            status="success",
            message=f"Successfully extracted PDF text, created {upserted_count} chunks, and upserted to Qdrant Cloud.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query", response_model=AnswerResponse, tags=["RAG"])
async def answer_question(request: QuestionRequest):
    """
    Complete RAG Pipeline: Vector Search -> Cohere Rerank -> Groq LLM grounded answer.
    """
    try:
        # Retrieve & Rerank
        retrieved, reranked, retrieval_time, rerank_time = retriever.retrieve_and_rerank(
            query=request.question,
            document_ids=request.document_ids,
        )

        # Generate Grounded Answer with Citations
        response = rag_generator.generate_answer(
            query=request.question,
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
        )

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/collection/info", tags=["Metadata"])
async def get_collection_info():
    """Get collection details and chunk stats from Qdrant Cloud."""
    try:
        return vector_store.get_collection_info()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)