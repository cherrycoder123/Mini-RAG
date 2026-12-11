# Mini RAG - Production Deployment Guide

This guide provides step-by-step instructions for deploying the Mini RAG application to production using:
- **GitHub** for source control
- **Render** for backend hosting
- **Vercel** for frontend hosting
- **Milvus / Zilliz Cloud** for vector database

---

## Prerequisites

Before starting, ensure you have:
1. **GitHub account** - for source control
2. **Render account** - for backend hosting (free tier available)
3. **Vercel account** - for frontend hosting (free tier available)
4. **Milvus / Zilliz Cloud account** - for vector database
5. **API keys** for:
   - Google Gemini (embeddings)
   - Cohere (reranking)
   - Groq (LLM)

---

## Step 1: Prepare GitHub Repository

### 1.1 Create the Repository

```bash
# Navigate to project root
cd /Users/bandacharan/Documents/Mini_rag/Mini\ _rag

# Initialize git (if not already)
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: Mini RAG application"

# Create repository on GitHub (via web UI or CLI)
# Then add remote and push:
git remote add origin https://github.com/YOUR_USERNAME/mini-rag.git
git branch -M main
git push -u origin main
```

### 1.2 Verify .gitignore

Ensure these are **NOT** committed (already in .gitignore):
- `.env` files
- `venv/` or `env/`
- `node_modules/`
- `.next/`
- `*.pyc`, `__pycache__/`
- `.DS_Store`

### 1.3 Verify .env.example Files

**Root `.env.example`** - Contains only placeholders
**Frontend `.env.example`** - Contains only placeholder

---

## Step 2: Deploy Backend to Render

### 2.1 Create Render Web Service

1. Go to [Render Dashboard](https://dashboard.render.com)
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub repository
4. Configure:

| Setting | Value |
|---------|-------|
| **Name** | `mini-rag-backend` |
| **Root Directory** | `backend` |
| **Runtime** | `Python 3` |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| **Instance Type** | `Free` |
| **Auto-Deploy** | `Yes` |
| **Health Check Path** | `/api/health` |

### 2.2 Add Environment Variables

In Render dashboard → **Environment** tab, add:

| Key | Value | Notes |
|-----|-------|-------|
| `MILVUS_URI` | Your Milvus/Zilliz cluster URI | From cluster dashboard |
| `MILVUS_API_KEY` | Your Milvus/Zilliz API key | From cluster dashboard (Secret) |
| `MILVUS_COLLECTION_NAME` | `mini_rag_documents` | |
| `PYTHON_VERSION` | `3.12.16` | Keeps Render on the tested Python runtime |
| `GEMINI_API_KEY` | `your-gemini-api-key` | From Google AI Studio (Secret) |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | |
| `EMBEDDING_DIM` | `768` | |
| `COHERE_API_KEY` | `your-cohere-api-key` | From Cohere Dashboard (Secret) |
| `RERANK_MODEL` | `rerank-v3.5` | |
| `GROQ_API_KEY` | `your-groq-api-key` | From Groq Console (Secret) |
| `LLM_MODEL` | `openai/gpt-oss-20b` | |
| `BACKEND_HOST` | `0.0.0.0` | |
| `BACKEND_PORT` | `8000` | Render sets `$PORT` automatically |
| `FRONTEND_URL` | `https://your-frontend.vercel.app` | **Update after Vercel deploy** |
| `CHUNK_SIZE` | `1000` | |
| `CHUNK_OVERLAP` | `150` | |
| `TOP_K_RETRIEVAL` | `20` | |
| `TOP_K_RERANK` | `12` | |

> ⚠️ **Important**: Mark all API keys as **Secret** in Render (lock icon).

### 2.3 Deploy and Test

1. Click **"Create Web Service"**
2. Wait for build and deploy (5-10 minutes)
3. Note your backend URL: `https://mini-rag-backend.onrender.com`

### 2.4 Test Backend Health

```bash
curl https://your-backend.onrender.com/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "mini-rag-backend",
  "milvus_connected": true,
  "timestamp": "2024-..."
}
```

---

## Step 3: Deploy Frontend to Vercel

### 3.1 Create Vercel Project

1. Go to [Vercel Dashboard](https://vercel.com/dashboard)
2. Click **"Add New..."** → **"Project"**
3. Import your GitHub repository
4. Configure:

| Setting | Value |
|---------|-------|
| **Framework Preset** | `Next.js` |
| **Root Directory** | `frontend` |
| **Build Command** | `npm run build` |
| **Output Directory** | `.next` (auto-detected) |
| **Install Command** | `npm install` |

### 3.2 Add Environment Variables

In Vercel project settings → **Environment Variables**, add:

| Key | Value | Environment |
|-----|-------|-------------|
| `NEXT_PUBLIC_API_BASE_URL` | `https://your-backend.onrender.com` | Production, Preview, Development |

> ⚠️ **No API keys in frontend** - only the backend URL.

### 3.3 Deploy and Test

1. Click **"Deploy"**
2. Wait for build (2-5 minutes)
3. Note your frontend URL: `https://your-frontend.vercel.app`

Frontend API requests are proxied through Vercel using the configured backend URL, so browser requests do not depend on Render CORS allowing the Vercel origin.

---

## Step 4: Verify Milvus / Zilliz Cloud

### 4.1 Check Milvus Configuration

1. Go to your Milvus or Zilliz Cloud dashboard
2. Verify:
   - Cluster is **running**
   - Collection `mini_rag_documents` is created on the first vector operation
   - Vector dimension: `768`
   - Metric: `COSINE`

### 4.2 Test Connection from Render

The backend will connect automatically on first request. Check Render logs for:
```
Starting Mini RAG Backend on 0.0.0.0:10000
Milvus Collection: mini_rag_documents
Embedding Model: models/gemini-embedding-001 (768 dims)
```

---

## Step 5: Environment Variables Checklist

### A. Render Backend Variables

| Variable | Required | Source |
|----------|----------|--------|
| `MILVUS_URI` | ✅ | Milvus/Zilliz Cloud Dashboard |
| `MILVUS_API_KEY` | ✅ | Milvus/Zilliz Cloud Dashboard |
| `MILVUS_COLLECTION_NAME` | ❌ (default) | `mini_rag_documents` |
| `GEMINI_API_KEY` | ✅ | Google AI Studio |
| `EMBEDDING_MODEL` | ❌ (default) | `models/gemini-embedding-001` |
| `EMBEDDING_DIM` | ❌ (default) | `768` |
| `COHERE_API_KEY` | ✅ | Cohere Dashboard |
| `RERANK_MODEL` | ❌ (default) | `rerank-v3.5` |
| `GROQ_API_KEY` | ✅ | Groq Console |
| `LLM_MODEL` | ❌ (default) | `openai/gpt-oss-20b` |
| `BACKEND_HOST` | ❌ (default) | `0.0.0.0` |
| `BACKEND_PORT` | ❌ (default) | Render sets `$PORT` |
| `FRONTEND_URL` | ✅ | Vercel URL |
| `CHUNK_SIZE` | ❌ (default) | `1000` |
| `CHUNK_OVERLAP` | ❌ (default) | `150` |
| `TOP_K_RETRIEVAL` | ❌ (default) | `20` |
| `TOP_K_RERANK` | ❌ (default) | `12` |

### B. Vercel Frontend Variables

| Variable | Required | Value |
|----------|----------|-------|
| `NEXT_PUBLIC_API_BASE_URL` | ✅ | `https://your-backend.onrender.com` |

---

## Step 6: Production Smoke Tests

Run these **after both deployments are complete**:

### 6.1 Frontend Loads
- [ ] Open `https://your-frontend.vercel.app`
- [ ] Page loads without errors
- [ ] Sidebar shows "Mini RAG" title
- [ ] Upload buttons visible

### 6.2 Backend Health
```bash
curl https://your-backend.onrender.com/api/health
```
- [ ] Returns `status: "healthy"`
- [ ] Returns `milvus_connected: true`

### 6.3 PDF Upload
- [ ] Click "Upload PDF" in sidebar
- [ ] Select a test PDF
- [ ] Enter title
- [ ] Click "Upload & Index"
- [ ] Success message appears
- [ ] Document appears in sidebar with chunk count

### 6.4 Pasted Text Ingestion
- [ ] Click "Paste Text" in sidebar
- [ ] Enter title and text content
- [ ] Click "Upload & Index"
- [ ] Success message appears
- [ ] Document appears in sidebar

### 6.5 Milvus Stores Vectors
- [ ] Check Milvus/Zilliz Dashboard → Collections
- [ ] `mini_rag_documents` has points > 0
- [ ] Points match chunk count from upload

### 6.6 Query Retrieval
- [ ] Ask a question about uploaded document
- [ ] Answer appears with inline citations [1], [2]
- [ ] Sources panel shows retrieved chunks

### 6.7 Reranking Works
- [ ] Check Sources panel → "Reranked Chunks"
- [ ] Purple "rerank" scores visible
- [ ] Different order than "Retrieved Chunks" (blue scores)

### 6.8 LLM Grounded Answers
- [ ] Answer contains specific facts from document
- [ ] Citations match source text
- [ ] No hallucinated information

### 6.9 Citations Link to Sources
- [ ] Click citation [1] in answer
- [ ] Corresponding chunk highlighted in Sources panel

### 6.10 No-Answer Behavior
- [ ] Ask unrelated question (e.g., "What is the capital of Mars?")
- [ ] Shows "No supporting information found" badge
- [ ] Empty citations array

### 6.11 Document Deletion
- [ ] Click trash icon on document in sidebar
- [ ] Confirm deletion
- [ ] Document removed from sidebar
- [ ] Milvus entity count reduced

---

## Expected URLs After Deployment

| Service | URL Pattern | Your URL |
|---------|-------------|----------|
| **GitHub Repo** | `https://github.com/YOUR_USERNAME/mini-rag` | |
| **Render Backend** | `https://mini-rag-backend.onrender.com` | |
| **Vercel Frontend** | `https://mini-rag-frontend.vercel.app` | |
| **API Docs** | `https://your-backend.onrender.com/docs` | |
| **Milvus/Zilliz Dashboard** | Your provider dashboard | |

---

## Troubleshooting

### Backend Health Fails
- Check Render logs for connection errors
- Verify `MILVUS_URI` and `MILVUS_API_KEY`
- Ensure the Milvus/Zilliz cluster is running

### CORS Errors
- Confirm Vercel has `NEXT_PUBLIC_API_BASE_URL` set for the deployment environment and redeploy after changing it.
- The frontend uses Vercel's `/api/backend` rewrite to reach Render; direct browser calls to Render bypass this proxy and require the Vercel origin in Render's `FRONTEND_URL`.

### Build Fails on Vercel
- Check `npm run build` locally first
- Ensure all dependencies in `package.json`
- Check TypeScript errors

### PDF Upload Fails
- Check file size (default limit: ~100MB on Render free)
- Verify PDF is not corrupted
- Check backend logs for PyMuPDF errors

### Query Returns No Results
- Verify document was uploaded successfully
- Check document ID filter (sidebar selection)
- Check Milvus has entities for the document

---

## Security Notes

✅ **Already configured:**
- API keys only in backend environment variables
- `.env` files in `.gitignore`
- Frontend has no API keys
- CORS restricted to frontend domain in production

⚠️ **For production hardening (future):**
- Add authentication/authorization
- Rate limiting
- Request size limits
- Input sanitization
- Audit logging

---

## Cost Estimation (Free Tiers)

| Service | Free Tier Limits | Estimated Cost |
|---------|------------------|----------------|
| Render | 750 hrs/month | $0 |
| Vercel | 100 GB bandwidth | $0 |
| Milvus/Zilliz Cloud | Depends on current provider plan | Check provider pricing |
| Google Gemini | 1,500 req/min | $0 |
| Cohere | 100 req/min | $0 |
| Groq | 30 req/min, 6K tokens/min | $0 |

**Total: $0/month** for development/small-scale use.

---

## Next Steps

After successful deployment:
1. Share the Vercel URL for demo
2. Add custom domain (optional)
3. Set up monitoring/alerts
4. Add authentication for multi-user
5. Implement conversation history
6. Add document management UI

---

## Support

If issues arise:
1. Check Render logs: Dashboard → Service → Logs
2. Check Vercel logs: Dashboard → Project → Functions → View Logs
3. Check Milvus/Zilliz logs in the provider dashboard
4. Verify all environment variables match exactly

**Do not share API keys or .env files** - use the checklist above to verify configuration.