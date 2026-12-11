/**
 * Centralized API client for backend communication.
 * Reads backend URL from environment variable.
 */

const configuredApiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  process.env.NEXT_PUBLIC_API_URL;

export const API_BASE_URL =
  configuredApiBaseUrl ||
  (process.env.NODE_ENV === 'development' ? 'http://localhost:8000' : '');

const API_REQUEST_BASE_URL = configuredApiBaseUrl
  ? '/api/backend'
  : API_BASE_URL;

export interface DocumentResponse {
  document_id: string;
  title: string;
  total_pages: number;
  total_chunks: number;
  processing_time_ms: number;
  status: string;
  message: string;
}

export interface DocumentListResponse {
  documents: DocumentResponse[];
}

export interface QuestionRequest {
  question: string;
  document_ids?: string[];
}

export interface Citation {
  index: number;
  chunk_id: string;
  document_id: string;
  snippet: string;
  title: string;
  page_number?: number;
}

export interface SourceSnippet {
  index: number;
  title: string;
  chunk_id: string;
  document_id: string;
  text: string;
  rerank_score?: number;
  vector_score?: number;
  page_number?: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  text: string;
  metadata: ChunkMetadata;
  vector_score: number;
  rerank_score?: number;
}

export interface ChunkMetadata {
  source: string;
  title: string;
  section?: string;
  page_number?: number;
  position: number;
  chunk_id: string;
  document_id: string;
  char_start: number;
  char_end: number;
  chunk_index: number;
}

export interface AnswerResponse {
  question: string;
  answer: string;
  citations: Citation[];
  source_snippets: SourceSnippet[];
  retrieved_chunks: RetrievedChunk[];
  reranked_chunks: RetrievedChunk[];
  retrieval_count: number;
  processing_time_ms: number;
  token_usage: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  };
  cost_estimate_usd: number;
  reranker_used: boolean;
  llm_model: string;
  no_answer: boolean;
  timestamp: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  milvus_connected: boolean;
  timestamp: string;
}

export interface QueryConfig {
  retrieval: {
    top_k: number;
    provider: string;
    distance_metric: string;
  };
  reranker: {
    model: string;
    provider: string;
    top_k_rerank: number;
    available: boolean;
  };
  llm: {
    model: string;
    provider: string;
    temperature: number;
    max_tokens: number;
  };
}

export interface RetrievalTestResponse {
  query: string;
  retrieved_chunks: RetrievedChunk[];
  retrieval_time_ms: number;
  count: number;
  total_chunks_searched: number;
}

export interface RerankTestResponse {
  query: string;
  retrieved_chunks: RetrievedChunk[];
  reranked_chunks: RetrievedChunk[];
  retrieval_time_ms: number;
  rerank_time_ms: number;
  reranker_used: boolean;
  total_chunks_searched: number;
}

async function fetchApi<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  if (!API_BASE_URL) {
    throw new Error(
      'Backend URL is not configured. Set NEXT_PUBLIC_API_BASE_URL in the Vercel project environment.'
    );
  }

  const url = `${API_REQUEST_BASE_URL}${endpoint}`;

  const headers = new Headers(options.headers);
  const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData;
  if (!isFormData && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(url, {
    ...options,
    headers,
  });

  const data = await response.json() as { detail?: unknown; error?: unknown };

  if (!response.ok) {
    const formatError = (value: unknown): string | undefined => {
      if (typeof value === 'string') return value;
      if (!Array.isArray(value)) return undefined;

      return value.map((issue) => {
        if (typeof issue === 'string') return issue;
        if (issue && typeof issue === 'object') {
          const item = issue as Record<string, unknown>;
          const message = typeof item.msg === 'string'
            ? item.msg
            : JSON.stringify(issue) ?? 'Invalid request';
          const location = Array.isArray(item.loc)
            ? item.loc.filter((part): part is string | number =>
              typeof part === 'string' || typeof part === 'number'
            ).join('.')
            : '';
          return location ? `${location}: ${message}` : message;
        }
        return String(issue);
      }).join('; ');
    };

    const errorMessage = formatError(data.detail) || formatError(data.error) || `HTTP ${response.status}`;
    throw new Error(errorMessage);
  }

  return data as T;
}

// Health check
export async function checkHealth(): Promise<HealthResponse> {
  return fetchApi<HealthResponse>('/api/health');
}

// Document ingestion
export async function uploadTextDocument(
  title: string,
  text: string
): Promise<DocumentResponse> {
  return fetchApi<DocumentResponse>('/api/documents/text', {
    method: 'POST',
    body: JSON.stringify({ title, text, source: 'text' }),
  });
}

export async function uploadPDFDocument(
  title: string,
  file: File
): Promise<DocumentResponse> {
  const formData = new FormData();
  formData.append('title', title);
  formData.append('file', file);

  return fetchApi<DocumentResponse>('/api/documents/upload', {
    method: 'POST',
    body: formData,
  });
}

export async function listDocuments(): Promise<DocumentListResponse> {
  return fetchApi<DocumentListResponse>('/api/documents');
}

export async function deleteDocument(documentId: string): Promise<DocumentResponse> {
  return fetchApi<DocumentResponse>(`/api/documents/${documentId}`, {
    method: 'DELETE',
  });
}

// Query
export async function askQuestion(request: QuestionRequest): Promise<AnswerResponse> {
  return fetchApi<AnswerResponse>('/api/query', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getQueryConfig(): Promise<QueryConfig> {
  return fetchApi<QueryConfig>('/api/query/config');
}

// Debug endpoints
export async function testRetrieval(
  query: string,
  documentIds?: string[]
): Promise<RetrievalTestResponse> {
  const params = new URLSearchParams({ query });
  if (documentIds?.length) {
    documentIds.forEach(id => params.append('document_ids', id));
  }
  return fetchApi<RetrievalTestResponse>(`/api/query/retrieval-test?${params}`);
}

export async function testRerank(
  query: string,
  documentIds?: string[]
): Promise<RerankTestResponse> {
  const params = new URLSearchParams({ query });
  if (documentIds?.length) {
    documentIds.forEach(id => params.append('document_ids', id));
  }
  return fetchApi<RerankTestResponse>(`/api/query/rerank-test?${params}`);
}

// Utility: Convert file to base64
export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = () => resolve((reader.result as string).split(',')[1]);
    reader.onerror = reject;
  });
}

// Format time helper
export function formatTime(ms: number): string {
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}