"""
Pydantic models for request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class DocumentSource(str, Enum):
    PDF = "pdf"
    TEXT = "text"


class ChunkMetadata(BaseModel):
    """Metadata for each document chunk."""
    source: DocumentSource
    title: str
    section: Optional[str] = None
    page_number: Optional[int] = None
    position: int
    chunk_id: str
    document_id: str
    char_start: int
    char_end: int
    chunk_index: int


class DocumentChunk(BaseModel):
    """A single document chunk with embedding."""
    id: str
    text: str
    embedding: List[float]
    metadata: ChunkMetadata


class UploadDocumentRequest(BaseModel):
    """Request to upload a document."""
    title: str = Field(..., min_length=1, max_length=200)
    text: Optional[str] = None
    source: DocumentSource = DocumentSource.TEXT


class UploadPDFRequest(BaseModel):
    """Request to upload a PDF file (base64 encoded)."""
    title: str = Field(..., min_length=1, max_length=200)
    file_base64: str = Field(..., description="Base64 encoded PDF file")
    source: DocumentSource = DocumentSource.PDF


class DocumentResponse(BaseModel):
    """Response after document upload/processing."""
    document_id: str
    title: str
    total_pages: int
    total_chunks: int
    processing_time_ms: float
    status: str
    message: str


class DocumentListResponse(BaseModel):
    """Response for listing documents."""
    documents: List[DocumentResponse]


class RetrievedChunk(BaseModel):
    """A retrieved chunk with score."""
    chunk_id: str
    document_id: str
    text: str
    metadata: ChunkMetadata
    vector_score: float
    rerank_score: Optional[float] = None


class RetrievalResponse(BaseModel):
    """Response from retrieval step."""
    query: str
    retrieved_chunks: List[RetrievedChunk]
    retrieval_time_ms: float
    total_chunks_searched: int


class RerankResponse(BaseModel):
    """Response from reranking step."""
    query: str
    reranked_chunks: List[RetrievedChunk]
    rerank_time_ms: float


class Citation(BaseModel):
    """Citation reference in answer."""
    index: int
    chunk_id: str
    document_id: str
    snippet: str
    title: str
    page_number: Optional[int] = None


class AnswerResponse(BaseModel):
    """Final answer response with citations and metadata."""
    question: str
    answer: str
    citations: List[Citation]
    source_snippets: List[Dict[str, Any]]
    retrieved_chunks: List[RetrievedChunk]
    reranked_chunks: List[RetrievedChunk]
    retrieval_count: int
    processing_time_ms: float
    token_usage: Dict[str, int]
    cost_estimate_usd: float
    reranker_used: bool
    llm_model: str
    no_answer: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class QuestionRequest(BaseModel):
    """Request to ask a question."""
    question: str = Field(..., min_length=1, max_length=1000)
    document_ids: Optional[List[str]] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    milvus_connected: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)