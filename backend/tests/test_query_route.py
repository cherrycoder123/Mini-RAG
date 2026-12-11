from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient


def test_query_route_awaits_retrieval_and_uses_question(monkeypatch):
    from app.main import app
    from app.models import AnswerResponse
    from app.routes import query as query_route

    question = "What is the refund policy?"
    answer = AnswerResponse(
        question=question,
        answer="I couldn't find enough information.",
        citations=[],
        source_snippets=[],
        retrieved_chunks=[],
        reranked_chunks=[],
        retrieval_count=0,
        processing_time_ms=1.0,
        token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        cost_estimate_usd=0.0,
        reranker_used=False,
        llm_model="test-model",
        no_answer=True,
    )
    retrieve = AsyncMock(return_value=([], 1.0, 0))
    rerank = Mock(return_value=([], 0.0, False))
    generate_answer = Mock(return_value=answer)
    monkeypatch.setattr(query_route.retriever, "retrieve", retrieve)
    monkeypatch.setattr(query_route.reranker, "rerank", rerank)
    monkeypatch.setattr(query_route.llm_service, "generate_answer", generate_answer)

    with TestClient(app) as client:
        response = client.post("/api/query", json={"question": question})

    assert response.status_code == 200
    retrieve.assert_awaited_once_with(query=question, document_ids=None)
    assert generate_answer.call_args.kwargs["query"] == question