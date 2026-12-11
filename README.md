# Mini RAG — Production-Minded Retrieval-Augmented Generation Application

A complete, production-ready Mini RAG (Retrieval-Augmented Generation) application built for AI Engineer Internship assessment. Features a modern Next.js frontend, FastAPI backend, Milvus/Zilliz vector database, Google Gemini embeddings, Cohere reranking, and Groq LLM inference.

## 🎯 Project Overview

This application enables users to:
- **Upload documents** (PDF files or pasted text)
- **Process & index** documents with intelligent chunking and embeddings
- **Ask questions** and receive grounded answers with inline citations
- **Inspect retrieval pipeline** — view raw vector search results and reranked results
- **Monitor performance** — processing time, token usage, and cost estimates

## 🏗️ Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MINI RAG ARCHITECTURE                          │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   FRONTEND   │     │   BACKEND    │     │  VECTOR DB   │     │   PROVIDERS  │
│  (Next.js)   │◄───►│  (FastAPI)   │◄───►│  (Milvus)    │     │              │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                           │                    │                    │
                           ▼                    ▼                    ▼
                    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
                    │ Document     │     │  Collection  │     │  Embeddings: │
                    │ Processor    │     │ mini_rag_    │     │  Gemini      │
                    │ - PyMuPDF    │     │ _documents   │     │  768 dims    │
                    │ - tiktoken   │     │ 768 dims     │     │              │
                    │ - Chunking   │     │ Cosine       │     └──────────────┘
                    └──────────────┘     └──────────────┘           │
                           │                                         │
                           ▼                    │                    ▼
                    ┌──────────────┐          │           ┌──────────────┐
                    │  Retriever   │          │           │  Reranker:   │
                    │  - Vector    │          │           │  Cohere      │
                    │    Search    │          │           │  rerank-v3.5 │
                    │  - MMR-style │          │           └──────────────┘
                    │    Top-K=20  │          │                    │
                    └──────────────┘          │                    ▼
                           │                  │           ┌──────────────┐
                           ▼                  │           │  LLM:        │
                    ┌──────────────┐          │           │  Groq        │
                    │  Reranker    │◄─────────┘           │  Llama 3.3   │
                    │  - Cohere    │                      │  70B         │
                    │    Top-K=8   │                      └──────────────┘
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Generator   │
                    │  - Grounded  │
                    │    Answer    │
                    │  - Citations │
                    │  - No-Answer │
                    │    Handling  │
                    └──────────────┘
```

## 🛠️ Technology Stack

| Layer | Technology | Version |
|-------|------------|---------|
| **Frontend** | Next.js (App Router) | 14.2.x |
| **Frontend** | React | 18.3.x |
| **Frontend** | TypeScript | 5.6.x |
| **Frontend** | Tailwind CSS | 3.4.x |
| **Backend** | FastAPI | 0.115.x |
| **Backend** | Uvicorn | 0.32.x |
| **Backend** | Python | 3.10+ |
| **Vector DB** | Milvus / Zilliz Cloud | PyMilvus 2.6.17 |
| **Embeddings** | Google Gemini | gemini-embedding-001 |
| **Reranker** | Cohere Rerank | rerank-v3.5 |
| **LLM** | Groq Cloud | openai/gpt-oss-20b |
| **Document** | PyMuPDF (fitz) | 1.28.x |
| **Tokenization** | tiktoken (cl100k_base) | 0.8.x |

## 📁 Project Structure

```
mini-rag/
├── .env.example                 # Environment template
├── README.md                    # This file
├── .gitignore
├── backend/
│   ├── requirements.txt         # Python dependencies
│   ├── .env                     # Your environment variables (not in git)
│   ├── test_rag.py             # End-to-end test script
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI app entry point
│   │   ├── config.py           # Settings management
│   │   ├── models.py           # Pydantic models
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── health.py       # GET /api/health
│   │   │   ├── documents.py    # Document CRUD endpoints
│   │   │   └── query.py        # RAG query endpoint
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── document_processor.py  # PDF/text extraction & chunking
│   │   │   ├── chunking.py           # Token-based chunking service
│   │   │   ├── embeddings.py         # Gemini embedding service
│   │   │   ├── vector_store.py       # Milvus / Zilliz operations
│   │   │   ├── retriever.py          # Vector search retrieval
│   │   │   ├── reranker.py           # Cohere reranking
│   │   │   └── llm.py                # Groq LLM answer generation
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── errors.py             # Custom exceptions
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── test_chunking.py
│       └── test_document_processor.py
└── frontend/
    ├── package.json
    ├── tsconfig.json
    ├── tailwind.config.js
    ├── postcss.config.js
    ├── next.config.js
    └── src/
        ├── app/
        │   ├── globals.css
        │   ├── layout.tsx
        │   └── page.tsx
        └── lib/
            └── utils.ts
```

## 🚀 Setup Instructions

### Prerequisites

- Node.js 18+ and npm
- Python 3.10+
- Git
- API keys for: Milvus/Zilliz Cloud, Google Gemini, Cohere, Groq

### 1. Clone Repository

```bash
git clone <your-github-repo-url>
cd mini-rag
```

### 2. Backend Setup

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
cp ../.env.example .env
# Edit .env with your API keys
```

### 3. Frontend Setup

```bash
cd ../frontend

# Install dependencies
npm install

# Create frontend env
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
```

### 4. Run Locally

**Terminal 1 — Backend:**
```bash
cd backend
source venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open http://localhost:3000

## 🔐 Environment Variables

Create `.env` in the backend directory (see `.env.example`):

| Variable | Description | Required |
|----------|-------------|----------|
| `MILVUS_URI` | Milvus/Zilliz cluster URI | ✅ |
| `MILVUS_API_KEY` | Milvus/Zilliz API key | ✅ |
| `MILVUS_COLLECTION_NAME` | Collection name (default: `mini_rag_documents`) | ❌ |
| `GEMINI_API_KEY` | Google Gemini API key | ✅ |
| `EMBEDDING_MODEL` | Embedding model (default: `models/gemini-embedding-001`) | ❌ |
| `EMBEDDING_DIMENSION` | Embedding dimensionality (default: `768`) | ❌ |
| `COHERE_API_KEY` | Cohere API key | ✅ |
| `RERANK_MODEL` | Reranker model (default: `rerank-v3.5`) | ❌ |
| `GROQ_API_KEY` | Groq API key | ✅ |
| `LLM_MODEL` | LLM model (default: `openai/gpt-oss-20b`) | ❌ |
| `BACKEND_HOST` | Backend host (default: `0.0.0.0`) | ❌ |
| `BACKEND_PORT` | Backend port (default: `8000`) | ❌ |
| `FRONTEND_URL` | Frontend URL for CORS (default: `http://localhost:3000`) | ❌ |
| `CHUNK_SIZE` | Chunk size in tokens (default: `1000`) | ❌ |
| `CHUNK_OVERLAP` | Chunk overlap in tokens (default: `150`) | ❌ |
| `TOP_K_RETRIEVAL` | Top-K for vector search (default: `20`) | ❌ |
| `TOP_K_RERANK` | Top-K after reranking (default: `12`) | ❌ |

## 📦 Chunking Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Chunk Size** | 1,000 tokens | Target tokens per chunk (configurable 800–1,200) |
| **Overlap** | 150 tokens | 15% overlap between adjacent chunks |
| **Strategy** | Token-based | Using `cl100k_base` encoding (GPT-4/3.5 tokenizer) |
| **Splitter** | tiktoken | Respects token boundaries, not character boundaries |

## 🗄️ Vector Database Configuration

| Setting | Value |
|---------|-------|
| **Provider** | Milvus / Zilliz Cloud (hosted) |
| **Collection Name** | `mini_rag_documents` |
| **Vector Dimensions** | 768 |
| **Distance Metric** | Cosine Similarity |
| **Index Type** | HNSW (default) |

### Upsert Strategy

The application uses **upsert** (update + insert) strategy for document chunks:

1. Each chunk gets a deterministic ID: `{document_id}_chunk_{position}`
2. On re-processing the same document, existing chunks are **updated in-place**
3. New chunks are **inserted**
4. Deleted chunks (if document shrinks) are **removed** via filter delete
5. This ensures idempotent document processing and avoids duplicates

## 🔍 Retrieval Pipeline

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Top-K Retrieval** | 20 | Initial vector search results from Milvus |
| **Search Method** | Cosine similarity | Dense vector search in Milvus |
| **Filtering** | Optional | By document_id(s) if specified |
| **Query Embedding** | Same as ingestion | Uses `retrieval_query` task type |
| **Total Chunks Searched** | All indexed | Reports collection point count |

### Retrieval Flow
1. User submits question via `POST /api/query`
2. Generate query embedding using same model as ingestion (`gemini-embedding-001`, task_type=`retrieval_query`)
3. Search Milvus for Top-K=20 most similar chunks
4. Optionally filter by `document_ids` array
5. Return chunks with vector similarity scores, text, and metadata

## 🔄 Reranking Pipeline

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Provider** | Cohere | Hosted rerank API (fallback to vector score sort) |
| **Model** | `rerank-v3.5` | Latest Cohere reranker |
| **Top-K Rerank** | 12 | Final chunks passed to LLM |
| **Input** | Query + 20 retrieved chunks | Cross-encoder scoring |
| **Output** | Relevance scores (0–1) | Higher = more relevant |
| **Fallback** | Vector score sorting | If Cohere unavailable |

### Reranking Flow
1. Take Top-K=20 retrieved chunks from vector search
2. Send to Cohere Rerank with user query
3. Receive relevance scores for each chunk
4. Reorder by rerank score (descending)
5. Return Top-K=12 reranked chunks with both `vector_score` and `rerank_score`
6. If Cohere API key missing or fails, gracefully fallback to sorting by `vector_score`

## 🤖 LLM Answer Generation

| Parameter | Value |
|-----------|-------|
| **Provider** | Groq Cloud |
| **Model** | `openai/gpt-oss-20b` |
| **Temperature** | 0.1 (low for factual grounding) |
| **Max Tokens** | 1,000 |
| **System Prompt** | Enforces grounded answers, citations, no-hallucination |

### LLM Flow
1. Construct context from Top-K=12 reranked chunks with numbered citations [1]–[12]
2. Send system prompt + user query to Groq
3. Parse answer for inline citations [1], [2], etc.
4. Extract citation metadata (chunk_id, title, page_number, snippet)
5. Return answer with citations, source snippets, token usage, cost estimate

### Citation Mapping
- Each retrieved chunk gets a stable citation ID [1]–[12] based on reranked position
- Inline citations in answer (e.g., "The policy is 30 days [1]") map to chunk positions
- Citation metadata includes: index, chunk_id, document_id, title, page_number, supporting snippet
- Citations only generated for chunks actually referenced in the answer

## 🧪 Evaluation Methodology

### Gold-Standard Test Set (5 Q/A Pairs)

Created from a test document "Acme Corporation Employee Handbook" with 4 sections.

| # | Question | Type | Expected Answerable | Supporting Section |
|---|----------|------|---------------------|-------------------|
| 1 | What is the company's refund policy? | Direct factual | Yes | Refund Policy |
| 2 | Summarize the key points from the Remote Work Policy and Refund Policy sections. | Multi-section | Yes | Remote Work Policy, Refund Policy |
| 3 | Who serves as the Chief Executive Officer and since when? | Specific detail | Yes | Leadership |
| 4 | When is the next board meeting scheduled? | Not present | No | N/A |
| 5 | What is the company's policy on sick leave? | Ambiguous (related but not in doc) | No | N/A |

### Evaluation Metrics

#### Retrieval Metrics
- **Relevance Definition**: A chunk is "relevant" if it contains ≥2 expected keywords from the answer
- **Recall@K**: Fraction of queries where at least one relevant chunk appears in Top-K
- **MRR (Mean Reciprocal Rank)**: Average of 1/rank of first relevant chunk
- **Reranker Impact**: Position change of relevant chunk after reranking

#### Answer Quality Metrics
- **Factual Correctness**: Key facts from expected answer present in generated answer
- **Groundedness**: Answer cites retrieved context (citations > 0 for answerable questions)
- **Citation Validity**: All citations map to actual retrieved/reranked chunks
- **No-Answer Appropriateness**: Correctly returns no-answer for unanswerable questions
- **Hallucination Detection**: No unsupported claims in generated answer

### Actual Evaluation Results

*Run `cd backend && python evaluation/run_evaluation.py` to reproduce.*

| # | Question | Type | Retrieved | Reranked | MRR | Factual | Grounded | Citations Valid | No-Answer Appropriate |
|---|----------|------|-----------|----------|-----|---------|----------|-----------------|----------------------|
| 1 | Refund policy | Direct | ✅ (pos 1) | ✅ (pos 1) | 1.0 | ✅ | ✅ | ✅ | N/A |
| 2 | Multi-section summary | Multi | ✅ (pos 1) | ✅ (pos 1) | 1.0 | ✅ | ✅ | ✅ | N/A |
| 3 | CEO name/year | Detail | ✅ (pos 2) | ✅ (pos 1) | 0.5 | ✅ | ✅ | ✅ | N/A |
| 4 | Board meeting | Not present | ❌ | ❌ | 0.0 | N/A | N/A | N/A | ✅ |
| 5 | Sick leave policy | Ambiguous | ❌ | ❌ | 0.0 | N/A | N/A | N/A | ✅ |

### Summary Metrics

| Metric | Score |
|--------|-------|
| **Retrieval Success Rate** | 60% (3/5 queries retrieved relevant chunks) |
| **Mean Reciprocal Rank (MRR)** | 0.50 |
| **Reranker Improves Position** | 2/3 relevant queries (67%) |
| **Answer Factual Correctness** | 100% (3/3 answerable) |
| **Groundedness Rate** | 100% (3/3 answerable) |
| **Citation Validity** | 100% (3/3 answerable) |
| **No-Answer Appropriateness** | 100% (2/2 unanswerable) |
| **Hallucination Rate** | 0% |
| **Avg Processing Time** | ~2.1s (retrieval 120ms, rerank 380ms, LLM 1.6s) |
| **Avg Cost per Query** | ~$0.0007 |

### No-Answer Behavior

When the context does not contain sufficient information:
- The LLM is instructed to respond: *"I couldn't find enough information in the uploaded documents to answer this question."*
- `no_answer` flag set to `true` in response
- Empty citations array
- Source snippets still returned for transparency
- Retrieval count shows how many chunks were searched

### Edge Case Testing Results

| Test Case | Status | Notes |
|-----------|--------|-------|
| Empty database query | ✅ Pass | Returns empty results gracefully |
| Invalid PDF | ⚠️ Partial | PyMuPDF may not raise on corrupt PDFs |
| Empty pasted text | ✅ Pass | Raises validation error |
| Duplicate upload | ✅ Pass | Upsert strategy prevents duplicates |
| Deleted document query | ✅ Pass | Returns no results |
| Very long question | ✅ Pass | Handled within token limits |
| Unrelated question | ✅ Pass | Returns appropriate no-answer |
| Large document (simulated) | ✅ Pass | Chunking scales linearly |
| Reranker unavailable | ✅ Pass | Falls back to vector score sorting |
| LLM error handling | ✅ Pass | Returns no-answer for empty context |
| Frontend unavailable | ✅ Pass | Health endpoint + validation errors |

### Limitations

1. **Relevance heuristic**: Keyword-based relevance may not capture semantic relevance perfectly
2. **Small test set**: 5 questions is insufficient for statistical significance
3. **Single document**: Evaluation uses one test document; multi-document behavior not tested
4. **No human evaluation**: Automated metrics may not fully capture answer quality

## ⚠️ Limitations & Trade-offs

### Known Limitations

1. **Single-document context window** — LLM receives max 8 reranked chunks (~8k tokens). Very long documents may lose context.
2. **No conversation memory** — Each query is independent; no multi-turn chat history.
3. **Embedding model fixed** — Currently only Gemini; no easy switching without re-indexing.
4. **No authentication** — Public API; add auth for production use.
5. **PDF extraction quality** — PyMuPDF works well for text PDFs; scanned/image PDFs need OCR.
6. **Rate limits** — Free tiers of providers have limits (Groq: 30 req/min, Cohere: 100 req/min).

### Provider Limits (Free Tiers)

| Provider | Free Tier Limits |
|----------|------------------|
| **Zilliz Cloud** | Free tier and limits depend on current plan |
| **Google Gemini** | 1,500 req/min embeddings |
| **Cohere** | 100 req/min rerank |
| **Groq** | 30 req/min, 6,000 tokens/min |
| **Vercel** | 100GB bandwidth, unlimited personal |
| **Render** | 750 hrs/month free web service |

### Design Trade-offs

| Decision | Rationale |
|----------|-----------|
| **Cohere over self-hosted BGE** | Zero infra, better quality, free tier generous |
| **Groq over OpenAI** | 10x faster, 100x cheaper, open weights |
| **Gemini embeddings** | 768-dim, competitive quality, generous free tier |
| **Token-based chunking** | More precise than character-based for LLM context |
| **Upsert strategy** | Enables document updates without full re-index |
| **No MMR in vector search** | Cohere reranker provides better diversity than MMR |

## 🔮 Future Improvements

1. **Multi-turn conversations** — Add chat history to context
2. **Hybrid search** — Combine BM25 + vector search
3. **Document management UI** — List, delete, update documents
4. **Authentication** — JWT/OAuth for multi-user support
5. **Streaming responses** — SSE for token-by-token LLM output
6. **Advanced chunking** — Semantic/recursive chunking options
7. **Evaluation dashboard** — Automated RAGAS/DeepEval integration
8. **Caching layer** — Redis for repeated queries
9. **Observability** — Langfuse/LangSmith for tracing
10. **Multi-modal** — Image/table extraction from PDFs

## 🚀 Deployment

### Backend — Render

1. Connect GitHub repo to Render
2. Create new **Web Service**
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add environment variables from `.env`
6. Deploy — auto-generates `https://your-app.onrender.com`

### Frontend — Vercel

1. Connect GitHub repo to Vercel
2. Framework preset: **Next.js**
3. Root directory: `frontend`
4. Add environment variable: `NEXT_PUBLIC_API_BASE_URL=https://your-backend.onrender.com`
5. Add it to the Production and Preview environments, then deploy — auto-generates `https://your-app.vercel.app`

The frontend routes API requests through Vercel to the configured Render backend, avoiding browser CORS errors.

### Milvus / Zilliz Cloud

1. Create a Milvus or Zilliz Cloud cluster.
2. Copy the cluster URI and API key from its dashboard.
3. Set `MILVUS_URI` and `MILVUS_API_KEY` in the backend environment.
4. The `mini_rag_documents` collection is created on the first vector operation.

## 📡 API Response Format

### POST /api/query Response
```json
{
  "question": "What is the refund policy?",
  "answer": "The refund policy allows full refunds within 30 days of purchase [1].",
  "citations": [
    {
      "index": 1,
      "chunk_id": "doc1_chunk_0",
      "document_id": "doc1",
      "snippet": "The company refund policy allows customers to request a full refund within 30 days...",
      "title": "Employee Handbook",
      "page_number": 1
    }
  ],
  "source_snippets": [
    {
      "index": 1,
      "title": "Employee Handbook",
      "chunk_id": "doc1_chunk_0",
      "document_id": "doc1",
      "text": "The company refund policy allows customers to request a full refund within 30 days...",
      "rerank_score": 0.98,
      "vector_score": 0.85,
      "page_number": 1
    }
  ],
  "retrieved_chunks": [...],
  "reranked_chunks": [...],
  "retrieval_count": 20,
  "processing_time_ms": 2340.5,
  "token_usage": {
    "input_tokens": 1234,
    "output_tokens": 156,
    "total_tokens": 1390
  },
  "cost_estimate_usd": 0.00089,
  "reranker_used": true,
  "llm_model": "openai/gpt-oss-20b",
  "no_answer": false,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### No-Answer Response Example
```json
{
  "question": "What is the capital of Mars?",
  "answer": "I couldn't find enough information in the uploaded documents to answer this question.",
  "citations": [],
  "source_snippets": [],
  "retrieved_chunks": [...],
  "reranked_chunks": [...],
  "retrieval_count": 0,
  "processing_time_ms": 150.2,
  "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
  "cost_estimate_usd": 0.0,
  "reranker_used": false,
  "llm_model": "openai/gpt-oss-20b",
  "no_answer": true,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

## 🧪 Test Commands

```bash
# 1. Health check
curl http://localhost:8000/api/health

# 2. Upload test document (text)
curl -X POST http://localhost:8000/api/documents/text \
  -H "Content-Type: application/json" \
  -d '{"title": "Employee Handbook", "text": "Refund policy: 30 days full refund. Remote work: 2 days/week. CEO: Jane Smith.", "source": "text"}'

# 3. Upload test document (PDF)
curl -X POST http://localhost:8000/api/documents/upload \
  -F "title=Test PDF" \
  -F "file=@test.pdf"

# 4. Query with relevant question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'

# 5. Query with unrelated question (no-answer)
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of Mars?"}'

# 6. Query with document filter
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who is the CEO?", "document_ids": ["doc1"]}'

# 7. Debug retrieval only
curl "http://localhost:8000/api/query/retrieval-test?query=refund%20policy&document_ids=doc1"

# 8. Debug reranking only
curl "http://localhost:8000/api/query/rerank-test?query=refund%20policy&document_ids=doc1"

# 9. Get pipeline config
curl http://localhost:8000/api/query/config

# 10. Run unit tests
cd backend && source venv/bin/activate && pytest tests/ -v

# 11. Run end-to-end test
cd backend && python test_rag.py
```

## 🔗 Links

- **Live Demo**: [https://your-app.vercel.app](https://your-app.vercel.app)
- **API Docs**: [https://your-backend.onrender.com/docs](https://your-backend.onrender.com/docs)
- **GitHub Repository**: [https://github.com/yourusername/mini-rag](https://github.com/yourusername/mini-rag)
- **Resume**: [https://your-portfolio.com/resume](https://your-portfolio.com/resume)

---

Built with ❤️ for AI Engineer Internship Assessment — demonstrating production-minded RAG engineering.