"""
Document ingestion routes: PDF upload, text upload, listing, deletion.
"""
import time
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Request
from typing import List, Optional

from app.config import settings
from app.services.document_processor import document_processor
from app.services.embeddings import embedding_service
from app.services.vector_store import vector_store
from app.models import (
    UploadDocumentRequest,
    UploadPDFRequest,
    DocumentResponse,
    DocumentListResponse,
    ErrorResponse,
)
from app.utils.rate_limiter import limiter

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/text", response_model=DocumentResponse)
@limiter.limit("10/minute")
async def upload_text_document(request: Request, payload: UploadDocumentRequest):
    """Upload and process a plain text document."""
    start_time = time.perf_counter()
    try:
        if not payload.text or not payload.text.strip():
            raise HTTPException(status_code=400, detail="Document text cannot be empty")

        # Process document (extract, chunk)
        chunks, total_pages, proc_time = await document_processor.process_document(
            title=payload.title,
            text=payload.text,
            source=payload.source,
        )

        # Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        # Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Upsert to Qdrant
        upserted_count = vector_store.upsert_chunks(chunks)

        total_time_ms = (time.perf_counter() - start_time) * 1000

        return DocumentResponse(
            document_id=chunks[0].metadata.document_id,
            title=payload.title,
            total_pages=total_pages,
            total_chunks=upserted_count,
            processing_time_ms=round(total_time_ms, 2),
            status="success",
            message=f"Successfully processed document into {upserted_count} chunks and upserted to Qdrant Cloud.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=DocumentResponse)
@limiter.limit("5/minute")
async def upload_pdf_document(
    request: Request,
    title: str = Form(..., min_length=1, max_length=200),
    file: UploadFile = File(...),
):
    """Upload and process a PDF document."""
    start_time = time.perf_counter()
    try:
        # Validate file type
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="File must be a PDF")

        # Read and encode PDF
        file_bytes = await file.read()
        import base64
        file_base64 = base64.b64encode(file_bytes).decode('utf-8')

        # Process document (extract, chunk)
        chunks, total_pages, proc_time = await document_processor.process_document(
            title=title,
            pdf_base64=file_base64,
            source="pdf",
        )

        # Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        # Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Upsert to Qdrant
        upserted_count = vector_store.upsert_chunks(chunks)

        total_time_ms = (time.perf_counter() - start_time) * 1000

        return DocumentResponse(
            document_id=chunks[0].metadata.document_id,
            title=title,
            total_pages=total_pages,
            total_chunks=upserted_count,
            processing_time_ms=round(total_time_ms, 2),
            status="success",
            message=f"Successfully extracted PDF text, created {upserted_count} chunks, and upserted to Qdrant Cloud.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    """List all uploaded documents (from Qdrant collection info)."""
    try:
        info = vector_store.get_collection_info()
        # Note: This is a simplified version. In production, you'd maintain a separate document registry.
        return DocumentListResponse(documents=[])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{document_id}", response_model=DocumentResponse)
async def delete_document(document_id: str):
    """Delete a document and its vectors from Qdrant."""
    try:
        success = vector_store.delete_document(document_id)
        if not success:
            raise HTTPException(status_code=404, detail="Document not found")

        return DocumentResponse(
            document_id=document_id,
            title="",
            total_pages=0,
            total_chunks=0,
            processing_time_ms=0,
            status="success",
            message=f"Document {document_id} deleted successfully.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))