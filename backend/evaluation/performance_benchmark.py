"""
Performance benchmark for Mini RAG pipeline.
Measures each stage of the ingestion and query pipeline.
"""
import asyncio
import os
import sys
import time
import json
import statistics
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from app.services.document_processor import document_processor
from app.services.embeddings import embedding_service
from app.services.vector_store import vector_store
from app.services.retriever import retriever
from app.services.reranker import reranker
from app.services.llm import llm_service


async def benchmark_ingestion(num_runs: int = 3):
    """Benchmark document ingestion pipeline."""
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
""" * 5  # Make it larger for more realistic timing

    results = {
        "extraction_times": [],
        "chunking_times": [],
        "embedding_times": [],
        "upsert_times": [],
        "total_ingestion_times": [],
        "chunks_per_run": [],
    }

    for run in range(num_runs):
        print(f"\n  Ingestion run {run + 1}/{num_runs}...")

        # Document processing (extraction + chunking)
        start = time.perf_counter()
        chunks, total_pages, proc_time = await document_processor.process_document(
            title="Employee Handbook",
            text=test_text,
        )
        extraction_chunking_time = (time.perf_counter() - start) * 1000
        results["extraction_times"].append(proc_time)
        results["chunking_times"].append(extraction_chunking_time - proc_time)

        # Embedding generation
        start = time.perf_counter()
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service.generate_embeddings(chunk_texts)
        embedding_time = (time.perf_counter() - start) * 1000
        results["embedding_times"].append(embedding_time)

        # Attach embeddings
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Upsert
        start = time.perf_counter()
        upserted = vector_store.upsert_chunks(chunks)
        upsert_time = (time.perf_counter() - start) * 1000
        results["upsert_times"].append(upsert_time)

        # Cleanup
        doc_id = chunks[0].metadata.document_id
        vector_store.delete_document(doc_id)

        total_time = extraction_chunking_time + embedding_time + upsert_time
        results["total_ingestion_times"].append(total_time)
        results["chunks_per_run"].append(len(chunks))

        print(f"    Chunks: {len(chunks)}, Total: {total_time:.0f}ms "
              f"(extract/chunk: {extraction_chunking_time:.0f}ms, "
              f"embed: {embedding_time:.0f}ms, upsert: {upsert_time:.0f}ms)")

    return results


async def benchmark_query(num_runs: int = 5):
    """Benchmark query pipeline."""
    # First create a test document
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

    chunks, _, _ = await document_processor.process_document(
        title="Employee Handbook",
        text=test_text,
    )
    chunk_texts = [c.text for c in chunks]
    embeddings = await embedding_service.generate_embeddings(chunk_texts)
    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding
    vector_store.upsert_chunks(chunks)
    doc_id = chunks[0].metadata.document_id

    test_questions = [
        "What is the refund policy?",
        "Who is the CEO?",
        "How many days remote work allowed?",
        "What was Q3 revenue?",
        "When is the next board meeting?",
    ]

    results = {
        "retrieval_times": [],
        "rerank_times": [],
        "llm_times": [],
        "total_times": [],
        "tokens_per_query": [],
        "costs": [],
    }

    for run in range(num_runs):
        print(f"\n  Query run {run + 1}/{num_runs}...")
        question = test_questions[run % len(test_questions)]

        # Full pipeline
        start = time.perf_counter()

        # Retrieve
        ret_start = time.perf_counter()
        retrieved_chunks, retrieval_time, _ = await retriever.retrieve(
            query=question, document_ids=[doc_id]
        )
        results["retrieval_times"].append(retrieval_time)

        # Rerank
        rr_start = time.perf_counter()
        reranked_chunks, rerank_time, _ = reranker.rerank(
            query=question, chunks=retrieved_chunks
        )
        results["rerank_times"].append(rerank_time)

        # LLM
        llm_start = time.perf_counter()
        response = llm_service.generate_answer(
            query=question,
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
            reranker_used=True,
        )
        llm_time = (time.perf_counter() - llm_start) * 1000
        results["llm_times"].append(llm_time)

        total_time = (time.perf_counter() - start) * 1000
        results["total_times"].append(total_time)
        results["tokens_per_query"].append(response.token_usage.get('total_tokens', 0))
        results["costs"].append(response.cost_estimate_usd)

        print(f"    Q: {question}")
        print(f"    Retrieval: {retrieval_time:.0f}ms, "
              f"Rerank: {rerank_time:.0f}ms, "
              f"LLM: {llm_time:.0f}ms, "
              f"Total: {total_time:.0f}ms, "
              f"Tokens: {response.token_usage.get('total_tokens', 0)}")

    # Cleanup
    vector_store.delete_document(doc_id)

    return results


def format_stats(times: list) -> dict:
    """Format timing statistics."""
    if not times:
        return {}
    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else 0,
    }


async def run_benchmarks():
    """Run all benchmarks."""
    print("=" * 70)
    print("MINI RAG - PERFORMANCE BENCHMARK")
    print("=" * 70)

    required = ['QDRANT_URL', 'QDRANT_API_KEY', 'GEMINI_API_KEY', 'COHERE_API_KEY', 'GROQ_API_KEY']
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        print(f"❌ Missing required env vars: {', '.join(missing)}")
        return None

    print("✅ Environment variables loaded")

    # Run ingestion benchmark
    print("\n📄 Ingestion Pipeline Benchmark (3 runs)...")
    ingestion_results = await benchmark_ingestion(3)

    print("\n🔍 Query Pipeline Benchmark (5 runs)...")
    query_results = await benchmark_query(5)

    # Summary
    print("\n" + "=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)

    print("\n📄 Ingestion Pipeline:")
    for key, label in [
        ("extraction_times", "PDF Extraction"),
        ("chunking_times", "Chunking"),
        ("embedding_times", "Embedding Generation"),
        ("upsert_times", "Qdrant Upsert"),
        ("total_ingestion_times", "Total Ingestion"),
    ]:
        stats = format_stats(ingestion_results[key])
        print(f"  {label}: {stats['mean']:.0f}ms (median: {stats['median']:.0f}ms, "
              f"min: {stats['min']:.0f}ms, max: {stats['max']:.0f}ms)")

    print(f"  Avg Chunks per Document: {statistics.mean(ingestion_results['chunks_per_run']):.0f}")

    print("\n🔍 Query Pipeline:")
    for key, label in [
        ("retrieval_times", "Vector Retrieval"),
        ("rerank_times", "Cohere Reranking"),
        ("llm_times", "LLM Generation"),
        ("total_times", "Total Query"),
    ]:
        stats = format_stats(query_results[key])
        print(f"  {label}: {stats['mean']:.0f}ms (median: {stats['median']:.0f}ms, "
              f"min: {stats['min']:.0f}ms, max: {stats['max']:.0f}ms)")

    print(f"  Avg Tokens per Query: {statistics.mean(query_results['tokens_per_query']):.0f}")
    print(f"  Avg Cost per Query: ${statistics.mean(query_results['costs']):.6f}")

    # Save results
    output = {
        "ingestion": {k: format_stats(v) for k, v in ingestion_results.items()},
        "query": {k: format_stats(v) for k, v in query_results.items()},
        "raw": {
            "ingestion": ingestion_results,
            "query": query_results,
        },
    }

    output_path = os.path.join(os.path.dirname(__file__), 'performance_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n📄 Results saved to: {output_path}")

    return output


if __name__ == "__main__":
    asyncio.run(run_benchmarks())