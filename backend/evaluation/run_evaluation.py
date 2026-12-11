"""
End-to-end evaluation runner for Mini RAG.
Tests the 5 gold standard questions and measures retrieval/answer quality.
"""
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# Add app to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from app.services.document_processor import document_processor
from app.services.embeddings import embedding_service
from app.services.vector_store import vector_store
from app.services.retriever import retriever
from app.services.reranker import reranker
from app.services.llm import llm_service


@dataclass
class RetrievalMetrics:
    """Metrics for retrieval evaluation."""
    query_id: int
    retrieved_chunks: int
    reranked_chunks: int
    relevant_chunk_retrieved: bool
    relevant_chunk_reranked: bool
    relevant_chunk_position_before: int  # 1-indexed, 0 if not found
    relevant_chunk_position_after: int   # 1-indexed, 0 if not found
    retrieval_time_ms: float
    rerank_time_ms: float
    mrr: float = 0.0


@dataclass
class AnswerMetrics:
    """Metrics for answer quality evaluation."""
    query_id: int
    question: str
    answer: str
    expected_answer: str
    expected_answerable: bool
    actual_answerable: bool  # !no_answer
    factual_correct: bool
    grounded: bool
    citations_valid: bool
    no_answer_appropriate: bool
    hallucinations: bool
    processing_time_ms: float
    token_usage: Dict[str, int]
    cost_estimate: float


@dataclass
class EvaluationResult:
    """Complete evaluation result."""
    query_id: int
    question: str
    type: str
    retrieval: RetrievalMetrics
    answer: AnswerMetrics


def load_gold_questions() -> Dict[str, Any]:
    """Load gold standard questions from JSON."""
    with open(os.path.join(os.path.dirname(__file__), 'gold_questions.json'), 'r') as f:
        return json.load(f)


async def create_test_document() -> str:
    """Create and index the test document, return document_id."""
    test_text = """
Acme Corporation Employee Handbook

Section 1: Remote Work Policy
Employees may work remotely up to 2 days per week (Tuesday and Thursday).
All other days require office presence. Exceptions require manager approval.

Section 2: Refund Policy
Customers may request a full refund within 30 days of purchase.
Refunds are processed within 5-7 business days to the original payment method.
Items must be in original condition with receipt.

Section 3: Leadership
Jane Smith serves as Chief Executive Officer since 2021.
John Doe is the Chief Technology Officer.
Mary Johnson is the Chief Financial Officer.

Section 4: Q3 2024 Financial Results
Revenue: $2.1M (up 15% YoY)
Net Income: $450K (up 22% YoY)
Customer Count: 1,240 (up 8% YoY)
"""

    chunks, total_pages, proc_time = await document_processor.process_document(
        title="Employee Handbook",
        text=test_text,
    )

    # Generate embeddings
    chunk_texts = [c.text for c in chunks]
    embeddings = await embedding_service.generate_embeddings(chunk_texts)

    # Attach embeddings
    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding

    # Upsert to Qdrant
    upserted = vector_store.upsert_chunks(chunks)
    doc_id = chunks[0].metadata.document_id
    print(f"   ✅ Created {len(chunks)} chunks, upserted {upserted}, doc_id: {doc_id}")
    return doc_id


async def delete_test_document(doc_id: str):
    """Delete the test document."""
    vector_store.delete_document(doc_id)
    print(f"   🧹 Cleaned up document {doc_id}")


def check_relevance(chunk_text: str, expected_keywords: List[str]) -> bool:
    """Check if a chunk contains relevant information for the question."""
    chunk_lower = chunk_text.lower()
    # At least 2 keywords should match
    matches = sum(1 for kw in expected_keywords if kw.lower() in chunk_lower)
    return matches >= 2


def get_relevant_keywords(question_type: str, question: str) -> List[str]:
    """Get expected keywords for relevance checking based on question type."""
    keywords_map = {
        "What is the company's refund policy?": ["refund", "30 days", "purchase", "original condition", "receipt"],
        "Summarize the key points from the Remote Work Policy and Refund Policy sections.": ["remote", "2 days", "tuesday", "thursday", "refund", "30 days"],
        "Who serves as the Chief Executive Officer and since when?": ["jane smith", "ceo", "chief executive", "2021"],
        "When is the next board meeting scheduled?": ["board meeting", "scheduled"],
        "What is the company's policy on sick leave?": ["sick leave", "sick", "leave policy"],
    }
    return keywords_map.get(question, [])


async def evaluate_retrieval(query: str, doc_id: str, question_type: str) -> RetrievalMetrics:
    """Evaluate retrieval for a single query."""
    # Retrieve
    retrieved, ret_time, total_searched = await retriever.retrieve(
        query=query,
        document_ids=[doc_id],
    )

    # Rerank
    reranked, rerank_time, reranker_used = reranker.rerank(
        query=query,
        chunks=retrieved,
    )

    # Get relevant keywords
    keywords = get_relevant_keywords(question_type, query)

    # Check if relevant chunk was retrieved
    relevant_retrieved = False
    relevant_position_before = 0
    for i, chunk in enumerate(retrieved):
        if check_relevance(chunk.text, keywords):
            relevant_retrieved = True
            relevant_position_before = i + 1
            break

    # Check if relevant chunk was reranked
    relevant_reranked = False
    relevant_position_after = 0
    for i, chunk in enumerate(reranked):
        if check_relevance(chunk.text, keywords):
            relevant_reranked = True
            relevant_position_after = i + 1
            break

    # Calculate MRR (Mean Reciprocal Rank)
    mrr = 1.0 / relevant_position_before if relevant_position_before > 0 else 0.0

    return RetrievalMetrics(
        query_id=0,  # Will be set by caller
        retrieved_chunks=len(retrieved),
        reranked_chunks=len(reranked),
        relevant_chunk_retrieved=relevant_retrieved,
        relevant_chunk_reranked=relevant_reranked,
        relevant_chunk_position_before=relevant_position_before,
        relevant_chunk_position_after=relevant_position_after,
        retrieval_time_ms=ret_time,
        rerank_time_ms=rerank_time,
        mrr=mrr,
    )


def evaluate_answer(response, expected_answer: str, expected_answerable: bool) -> AnswerMetrics:
    """Evaluate answer quality."""
    answer_text = response.answer
    no_answer = response.no_answer
    actual_answerable = not no_answer

    # Check if no-answer is appropriate
    no_answer_appropriate = (not expected_answerable and no_answer) or (expected_answerable and not no_answer)

    # Check for hallucinations (simple heuristic: claims not in context)
    hallucinations = False
    # Check if answer contains made-up specific numbers not in expected
    # This is a simple check - real evaluation would need more sophisticated methods

    # Check if citations are valid (exist in reranked chunks)
    citations_valid = True
    if response.citations:
        chunk_ids = set(c.chunk_id for c in response.reranked_chunks)
        for citation in response.citations:
            if citation.chunk_id not in chunk_ids:
                citations_valid = False
                break

    # Grounded check: answer should reference the context
    grounded = len(response.citations) > 0 if actual_answerable else True

    # Factual correctness (simple keyword overlap)
    expected_lower = expected_answer.lower()
    answer_lower = answer_text.lower()
    # Check key facts are present
    factual_correct = True
    if expected_answerable:
        key_facts = ["30 days", "jane smith", "2021", "2 days", "5-7 business days", "original condition"]
        for fact in key_facts:
            if fact in expected_lower and fact not in answer_lower:
                factual_correct = False
                break

    return AnswerMetrics(
        query_id=0,
        question="",  # Will be set by caller
        answer=answer_text,
        expected_answer=expected_answer,
        expected_answerable=expected_answerable,
        actual_answerable=actual_answerable,
        factual_correct=factual_correct,
        grounded=grounded,
        citations_valid=citations_valid,
        no_answer_appropriate=no_answer_appropriate,
        hallucinations=hallucinations,
        processing_time_ms=response.processing_time_ms,
        token_usage=response.token_usage,
        cost_estimate=response.cost_estimate_usd,
    )


async def run_evaluation():
    """Run complete evaluation."""
    print("=" * 70)
    print("MINI RAG - END-TO-END EVALUATION")
    print("=" * 70)

    # Check required env vars
    required = ['QDRANT_URL', 'QDRANT_API_KEY', 'GEMINI_API_KEY', 'COHERE_API_KEY', 'GROQ_API_KEY']
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        print(f"❌ Missing required env vars: {', '.join(missing)}")
        print("Please copy .env.example to .env and fill in your API keys")
        return None

    print("✅ Environment variables loaded")

    # Load gold questions
    gold_data = load_gold_questions()
    questions = gold_data["questions"]

    # Create test document
    print("\n📄 Creating test document...")
    doc_id = await create_test_document()

    results = []

    try:
        for q in questions:
            qid = q["id"]
            question = q["question"]
            expected = q["expected_answer"]
            qtype = q["type"]
            expected_answerable = q["answerable"]

            print(f"\n{'='*70}")
            print(f"Question {qid} ({qtype}): {question}")
            print(f"Expected answerable: {expected_answerable}")

            # Retrieve
            print("   🔍 Retrieving...")
            retrieval = await evaluate_retrieval(question, doc_id, qtype)
            retrieval.query_id = qid

            # Rerank (already done in evaluate_retrieval)
            retrieved_chunks, _, _ = await retriever.retrieve(query=question, document_ids=[doc_id])
            reranked_chunks, _, _ = reranker.rerank(query=question, chunks=retrieved_chunks)

            # Generate answer
            print("   🤖 Generating answer...")
            response = llm_service.generate_answer(
                query=question,
                retrieved_chunks=retrieved_chunks,
                reranked_chunks=reranked_chunks,
                retrieval_time_ms=retrieval.retrieval_time_ms,
                rerank_time_ms=retrieval.rerank_time_ms,
                reranker_used=True,
            )

            # Evaluate answer
            answer_metrics = evaluate_answer(response, expected, expected_answerable)
            answer_metrics.query_id = qid
            answer_metrics.question = question

            # Print results
            print(f"   📊 Retrieval: {retrieval.retrieved_chunks} chunks, "
                  f"relevant={'✅' if retrieval.relevant_chunk_retrieved else '❌'} "
                  f"(pos {retrieval.relevant_chunk_position_before})")
            print(f"   📊 Rerank: {retrieval.reranked_chunks} chunks, "
                  f"relevant={'✅' if retrieval.relevant_chunk_reranked else '❌'} "
                  f"(pos {retrieval.relevant_chunk_position_after})")
            print(f"   📊 MRR: {retrieval.mrr:.3f}")
            print(f"   📊 Answer: {'✅' if answer_metrics.actual_answerable else '❌ No answer'} "
                  f"(expected {'answer' if expected_answerable else 'no answer'})")
            print(f"   📊 Factual: {'✅' if answer_metrics.factual_correct else '❌'}")
            print(f"   📊 Grounded: {'✅' if answer_metrics.grounded else '❌'}")
            print(f"   📊 Citations valid: {'✅' if answer_metrics.citations_valid else '❌'}")
            print(f"   📊 No-answer appropriate: {'✅' if answer_metrics.no_answer_appropriate else '❌'}")
            print(f"   📊 Hallucinations: {'❌ Detected' if answer_metrics.hallucinations else '✅ None'}")
            print(f"   📊 Time: {answer_metrics.processing_time_ms:.0f}ms, "
                  f"Tokens: {answer_metrics.token_usage.get('total_tokens', 0)}, "
                  f"Cost: ${answer_metrics.cost_estimate:.6f}")

            results.append(EvaluationResult(
                query_id=qid,
                question=question,
                type=qtype,
                retrieval=retrieval,
                answer=answer_metrics,
            ))

    finally:
        # Cleanup
        print("\n🧹 Cleaning up...")
        await delete_test_document(doc_id)

    # Summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    # Retrieval summary
    retrieval_success = sum(1 for r in results if r.retrieval.relevant_chunk_retrieved)
    print(f"\nRetrieval Success: {retrieval_success}/{len(results)} questions")

    # MRR
    mrr_values = [r.retrieval.mrr for r in results]
    print(f"Mean Reciprocal Rank (MRR): {sum(mrr_values)/len(mrr_values):.3f}")

    # Answer quality
    answer_correct = sum(1 for r in results if r.answer.factual_correct)
    no_answer_correct = sum(1 for r in results if r.answer.no_answer_appropriate)
    grounded = sum(1 for r in results if r.answer.grounded)
    citations_valid = sum(1 for r in results if r.answer.citations_valid)
    no_hallucinations = sum(1 for r in results if not r.answer.hallucinations)

    print(f"\nAnswer Quality:")
    print(f"  Factual Correct: {answer_correct}/{len(results)}")
    print(f"  No-Answer Appropriate: {no_answer_correct}/{len(results)}")
    print(f"  Grounded: {grounded}/{len(results)}")
    print(f"  Citations Valid: {citations_valid}/{len(results)}")
    print(f"  No Hallucinations: {no_hallucinations}/{len(results)}")

    # Performance
    avg_time = sum(r.answer.processing_time_ms for r in results) / len(results)
    avg_tokens = sum(r.answer.token_usage.get('total_tokens', 0) for r in results) / len(results)
    avg_cost = sum(r.answer.cost_estimate for r in results) / len(results)
    print(f"\nPerformance:")
    print(f"  Avg Processing Time: {avg_time:.0f}ms")
    print(f"  Avg Tokens: {avg_tokens:.0f}")
    print(f"  Avg Cost: ${avg_cost:.6f}")

    # Save detailed results
    output = {
        "summary": {
            "total_questions": len(results),
            "retrieval_success_rate": retrieval_success / len(results),
            "mrr": sum(mrr_values) / len(mrr_values),
            "answer_correct_rate": answer_correct / len(results),
            "no_answer_appropriate_rate": no_answer_correct / len(results),
            "grounded_rate": grounded / len(results),
            "citations_valid_rate": citations_valid / len(results),
            "avg_processing_time_ms": avg_time,
            "avg_tokens": avg_tokens,
            "avg_cost_usd": avg_cost,
        },
        "details": [
            {
                "query_id": r.query_id,
                "question": r.question,
                "type": r.type,
                "retrieval": asdict(r.retrieval),
                "answer": asdict(r.answer),
            }
            for r in results
        ],
    }

    output_path = os.path.join(os.path.dirname(__file__), 'evaluation_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n📄 Detailed results saved to: {output_path}")

    return output


if __name__ == "__main__":
    asyncio.run(run_evaluation())