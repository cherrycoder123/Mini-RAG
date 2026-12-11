"""
End-to-end test script for Mini RAG backend.
Run this after setting up .env with valid API keys.
"""
import asyncio
import os
import sys
from dotenv import load_dotenv

# Load environment
load_dotenv()


async def test_pipeline():
    """Test the complete RAG pipeline."""
    print("=" * 60)
    print("MINI RAG - END-TO-END TEST")
    print("=" * 60)

    # Check required env vars
    required = ['MILVUS_URI', 'MILVUS_API_KEY', 'GEMINI_API_KEY', 'COHERE_API_KEY', 'GROQ_API_KEY']
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        print(f"❌ Missing required env vars: {', '.join(missing)}")
        print("Please copy .env.example to .env and fill in your API keys")
        return False

    print("✅ Environment variables loaded")

    # Import after env is loaded
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))
    from app.services.document_processor import document_processor
    from app.services.embeddings import embedding_service
    from app.services.vector_store import vector_store
    from app.services.retriever import retriever
    from app.services.reranker import reranker
    from app.services.llm import llm_service

    # Test 1: Milvus connection
    print("\n📡 Test 1: Milvus Connection")
    try:
        ok = vector_store.health_check()
        print(f"   Milvus connected: {ok}")
        info = vector_store.get_collection_info()
        print(f"   Collection: {info['name']} | Points: {info['points_count']}")
    except Exception as e:
        print(f"   ❌ Milvus error: {e}")
        return False

    # Test 2: Document processing
    print("\n📄 Test 2: Document Processing & Indexing")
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

    try:
        chunks, total_pages, proc_time = await document_processor.process_document(
            title="Employee Handbook",
            text=test_text,
        )
        print(f"   Created {len(chunks)} chunks in {proc_time:.0f}ms")

        # Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)

        # Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        upserted = vector_store.upsert_chunks(chunks)
        print(f"   Upserted {upserted} chunks to Milvus")

        doc_id = chunks[0].metadata.document_id
        print(f"   Document ID: {doc_id}")
    except Exception as e:
        print(f"   ❌ Processing error: {e}")
        return False

    # Test 3: Retrieval
    print("\n🔍 Test 3: Vector Retrieval")
    try:
        retrieved, ret_time, count = await retriever.retrieve(
            query="What is the refund policy?",
            document_ids=[doc_id],
        )
        print(f"   Retrieved: {len(retrieved)} chunks in {ret_time:.0f}ms (searched {count} total)")
        if retrieved:
            print(f"   Top chunk score: {retrieved[0].vector_score:.4f}")
    except Exception as e:
        print(f"   ❌ Retrieval error: {e}")
        return False

    # Test 4: Reranking
    print("\n🔄 Test 4: Cohere Reranking")
    try:
        reranked, rerank_time, reranker_used = reranker.rerank(
            query="What is the refund policy?",
            chunks=retrieved,
        )
        print(f"   Reranked: {len(reranked)} chunks in {rerank_time:.0f}ms (reranker_used: {reranker_used})")
        if reranked:
            print(f"   Top chunk rerank score: {reranked[0].rerank_score:.4f}")
    except Exception as e:
        print(f"   ❌ Reranking error: {e}")
        return False

    # Test 5: Answer Generation
    print("\n🤖 Test 5: Grounded Answer Generation")
    test_questions = [
        "What is the refund policy?",
        "Who is the CEO?",
        "How many days remote work allowed?",
        "What was Q3 revenue?",
        "When is the next board meeting?",  # Should return no-answer
    ]

    for q in test_questions:
        try:
            retrieved, ret_time, _ = await retriever.retrieve(query=q, document_ids=[doc_id])
            reranked, rerank_time, reranker_used = reranker.rerank(query=q, chunks=retrieved)
            response = llm_service.generate_answer(
                query=q,
                retrieved_chunks=retrieved,
                reranked_chunks=reranked,
                retrieval_time_ms=ret_time,
                rerank_time_ms=rerank_time,
                reranker_used=reranker_used,
            )
            print(f"\n   Q: {q}")
            print(f"   A: {response.answer[:120]}...")
            print(f"   No-answer: {response.no_answer} | Citations: {len(response.citations)} | Tokens: {response.token_usage['total_tokens']} | Cost: ${response.cost_estimate_usd:.6f} | Time: {response.processing_time_ms:.0f}ms | Reranker: {response.reranker_used} | Model: {response.llm_model}")
        except Exception as e:
            print(f"   ❌ Answer error for '{q}': {e}")
            return False

    # Test 6: Cleanup
    print("\n🧹 Test 6: Cleanup")
    try:
        vector_store.delete_document(doc_id)
        print(f"   Deleted document {doc_id}")
    except Exception as e:
        print(f"   ⚠️ Cleanup warning: {e}")

    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = asyncio.run(test_pipeline())
    sys.exit(0 if success else 1)