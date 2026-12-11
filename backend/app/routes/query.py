"""
Query route: Complete RAG pipeline endpoint.
"""
from fastapi import APIRouter, HTTPException, Request

from app.services.retriever import retriever
from app.services.reranker import reranker
from app.services.llm import llm_service
from app.models import QuestionRequest, AnswerResponse
from app.utils.rate_limiter import limiter

router = APIRouter(prefix="/api", tags=["RAG"])


@router.post("/query", response_model=AnswerResponse)
@limiter.limit("10/minute")
async def answer_question(request: Request, payload: QuestionRequest):
    """
    Complete RAG Pipeline:
    1. Query embedding
    2. Top-K retrieval from Qdrant
    3. Cohere Reranking (with fallback to vector score sorting)
    4. Context construction
    5. Groq LLM grounded answer generation
    6. Citation mapping
    7. No-answer handling
    """
    try:
        # Step 1 & 2: Query embedding + Vector retrieval
        retrieved_chunks, retrieval_time, retrieval_count = await retriever.retrieve(
            query=payload.question,
            document_ids=payload.document_ids,
        )

        # Step 3: Reranking
        reranked_chunks, rerank_time, reranker_used = reranker.rerank(
            query=payload.question,
            chunks=retrieved_chunks,
        )

        # Step 4, 5, 6, 7: LLM answer generation with citations and no-answer handling
        response = llm_service.generate_answer(
            query=payload.question,
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
            reranker_used=reranker_used,
        )

        return response
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/query/retrieval-test")
async def retrieval_test(query: str, document_ids: list[str] = None):
    """Debug endpoint to test retrieval only (no LLM)."""
    try:
        retrieved_chunks, retrieval_time, count = await retriever.retrieve(
            query=query,
            document_ids=document_ids,
        )
        return {
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_time_ms": retrieval_time,
            "count": len(retrieved_chunks),
            "total_chunks_searched": count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/query/rerank-test")
async def rerank_test(query: str, document_ids: list[str] = None):
    """Debug endpoint to test retrieval + reranking (no LLM)."""
    try:
        retrieved_chunks, retrieval_time, count = await retriever.retrieve(
            query=query,
            document_ids=document_ids,
        )
        reranked_chunks, rerank_time, reranker_used = reranker.rerank(
            query=query,
            chunks=retrieved_chunks,
        )
        return {
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "reranked_chunks": reranked_chunks,
            "retrieval_time_ms": retrieval_time,
            "rerank_time_ms": rerank_time,
            "reranker_used": reranker_used,
            "total_chunks_searched": count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/query/config")
async def query_config():
    """Get current query pipeline configuration."""
    return {
        "retrieval": {
            "top_k": 20,
            "provider": "Qdrant Cloud",
            "distance_metric": "cosine",
        },
        "reranker": reranker.get_config(),
        "llm": llm_service.get_config(),
    }