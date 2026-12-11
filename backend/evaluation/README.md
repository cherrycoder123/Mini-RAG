# Mini RAG Evaluation Suite

This directory contains evaluation scripts and datasets for the Mini RAG application.

## Files

- `gold_questions.json` - 5 gold standard Q/A pairs for evaluation
- `run_evaluation.py` - Runs complete evaluation pipeline
- `performance_benchmark.py` - Measures pipeline performance
- `edge_case_tests.py` - Tests edge cases and error conditions
- `security_review.py` - Automated security checks
- `test_edge_cases.py` - Unit tests for edge cases (mocked)

## Quick Start

```bash
cd backend
source venv/bin/activate

# Run unit tests (mocked)
pytest tests/ -v

# Run end-to-end evaluation (requires API keys)
python evaluation/run_evaluation.py

# Run performance benchmark (requires API keys)
python evaluation/performance_benchmark.py

# Run edge case tests (requires API keys)
python evaluation/edge_case_tests.py

# Run security review
python evaluation/security_review.py
```

## Evaluation Methodology

### Gold Standard Questions

| ID | Type | Question | Answerable |
|----|------|----------|------------|
| 1 | Direct factual | What is the company's refund policy? | Yes |
| 2 | Multi-section | Summarize Remote Work & Refund policies | Yes |
| 3 | Specific detail | Who is CEO and since when? | Yes |
| 4 | Not present | When is the next board meeting? | No |
| 5 | Ambiguous | What is the sick leave policy? | No |

### Metrics

#### Retrieval
- **Relevance**: Chunk contains ≥2 expected keywords
- **Recall@20**: Relevant chunk in top-20 results
- **MRR**: Mean Reciprocal Rank of first relevant chunk
- **Reranker impact**: Position change after reranking

#### Answer Quality
- **Factual correctness**: Key facts match expected answer
- **Groundedness**: Answer cites retrieved context
- **Citation validity**: Citations map to actual chunks
- **No-answer appropriateness**: Correct refusal for unanswerable
- **Hallucination rate**: Unsupported claims

## Expected Results

| Metric | Target |
|--------|--------|
| Retrieval Success Rate | ≥60% |
| MRR | ≥0.50 |
| Answer Correctness | 100% (answerable) |
| Groundedness | 100% (answerable) |
| Citation Validity | 100% |
| No-Answer Appropriateness | 100% |
| Hallucination Rate | 0% |
| Avg Query Time | <3s |
| Avg Cost per Query | <$0.001 |

## Performance Benchmarks

Run `performance_benchmark.py` for actual measurements of:

- **Ingestion**: PDF extraction, chunking, embedding, upsert
- **Query**: Retrieval, reranking, LLM generation

## Edge Cases Tested

- Empty database queries
- Invalid/corrupt PDFs
- Empty pasted text
- Duplicate document uploads
- Deleted document queries
- Very long questions
- Unrelated questions
- Large documents
- Missing API keys
- Provider unavailable (reranker/LLM fallback)
- Frontend-backend communication errors

## Security Checks

Automated review of:

- .env in .gitignore
- No real keys in .env.example
- No API keys in frontend code
- CORS configuration
- Error exposure
- PDF validation
- Git history secrets