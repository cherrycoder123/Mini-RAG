'use client';

import { useState, useEffect, useCallback } from 'react';
import { AlertCircle } from 'lucide-react';
import Sidebar from '@/components/Sidebar';
import ChatWindow from '@/components/ChatWindow';
import SourcesPanel from '@/components/SourcesPanel';
import LoadingState from '@/components/LoadingState';
import {
  type DocumentResponse,
  type AnswerResponse,
  API_BASE_URL,
  checkHealth,
  listDocuments,
  deleteDocument,
  askQuestion,
} from '@/lib/api';

export default function Home() {
  // State
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Array<{
    type: 'question' | 'answer';
    content?: string;
    answerData?: AnswerResponse;
  }>>([]);
  const [isQuerying, setIsQuerying] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [backendStatus, setBackendStatus] = useState<'checking' | 'healthy' | 'degraded' | 'unavailable'>('checking');

  // Load documents on mount and when selected document changes
  const loadDocuments = useCallback(async () => {
    try {
      const response = await listDocuments();
      setDocuments(response.documents);
    } catch (error) {
      console.error('Failed to load documents:', error);
    }
  }, []);

  // Check backend health on mount
  useEffect(() => {
    const checkBackend = async () => {
      try {
        const health = await checkHealth();
        setBackendStatus(health.status === 'healthy' ? 'healthy' : 'degraded');
        if (health.status === 'healthy') {
          loadDocuments();
        }
      } catch {
        setBackendStatus('unavailable');
      }
    };
    checkBackend();
  }, [loadDocuments]);

  // Handle document upload success
  const handleUploadSuccess = (doc: DocumentResponse) => {
    setDocuments((prev) => [doc, ...prev]);
    setSelectedDocumentId(doc.document_id);
  };

  // Handle document deletion
  const handleDeleteDocument = async (id: string) => {
    setDeletingId(id);
    try {
      await deleteDocument(id);
      setDocuments((prev) => prev.filter((d) => d.document_id !== id));
      if (selectedDocumentId === id) {
        setSelectedDocumentId(null);
      }
    } catch (error) {
      console.error('Failed to delete document:', error);
    } finally {
      setDeletingId(null);
    }
  };

  // Handle question submission
  const handleSendQuestion = async (question: string) => {
    if (!question.trim() || isQuerying) return;

    // Add user message
    setMessages((prev) => [...prev, { type: 'question', content: question }]);
    setIsQuerying(true);
    setQueryError(null);
    setHighlightedChunkId(null);

    try {
      const response = await askQuestion({
        question,
        document_ids: selectedDocumentId ? [selectedDocumentId] : undefined,
      });

      // Add AI response
      setMessages((prev) => [...prev, { type: 'answer', answerData: response }]);
    } catch (error) {
      setQueryError(error instanceof Error ? error.message : 'Failed to get answer');
    } finally {
      setIsQuerying(false);
    }
  };

  // Handle citation click
  const handleCitationClick = (index: number) => {
    const lastAnswer = messages[messages.length - 1]?.answerData;
    if (!lastAnswer) return;

    const citation = lastAnswer.citations.find((c) => c.index === index);
    if (!citation) return;

    // Find chunk in reranked chunks first, then retrieved
    let chunk = lastAnswer.reranked_chunks.find((c) => c.chunk_id === citation.chunk_id);
    if (!chunk) {
      chunk = lastAnswer.retrieved_chunks.find((c) => c.chunk_id === citation.chunk_id);
    }

    if (chunk) {
      setHighlightedChunkId(chunk.chunk_id);
      // Scroll to source panel if on mobile
      const panel = document.getElementById('sources-panel');
      panel?.scrollIntoView({ behavior: 'smooth' });
    }
  };

  // Refresh documents
  const handleRefresh = async () => {
    setIsRefreshing(true);
    try {
      await loadDocuments();
    } finally {
      setIsRefreshing(false);
    }
  };

  // Backend unavailable UI
  if (backendStatus === 'unavailable') {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-8">
        <div className="max-w-md text-center">
          <div className="p-4 bg-red-50 rounded-2xl mb-4">
            <AlertCircle className="w-10 h-10 text-red-500 mx-auto" />
          </div>
          <h1 className="text-xl font-bold text-gray-900 mb-2">Backend Unavailable</h1>
          <p className="text-gray-500 mb-6">
            {API_BASE_URL ? (
              <>Cannot connect to the Mini RAG backend at <code className="bg-gray-100 px-1 rounded">{API_BASE_URL}</code>.</>
            ) : (
              <>The backend URL is not configured. Set <code className="bg-gray-100 px-1 rounded">NEXT_PUBLIC_API_BASE_URL</code> in Vercel to your Render service URL.</>
            )}
          </p>
          <button
            onClick={() => window.location.reload()}
            className="btn-primary w-full"
          >
            Retry Connection
          </button>
          {process.env.NODE_ENV === 'development' && (
            <div className="mt-4 text-xs text-gray-400">
              Make sure the backend is running: <code className="bg-gray-100 px-1 rounded">uvicorn app.main:app --reload</code>
            </div>
          )}
        </div>
      </div>
    );
  }

  // Loading backend check
  if (backendStatus === 'checking') {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <LoadingState message="Connecting to backend..." fullPage />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 flex">
      {/* Sidebar */}
      <Sidebar
        documents={documents}
        selectedDocumentId={selectedDocumentId}
        onSelectDocument={setSelectedDocumentId}
        onDeleteDocument={handleDeleteDocument}
        onUploadSuccess={handleUploadSuccess}
        onRefresh={handleRefresh}
        isRefreshing={isRefreshing}
        deletingId={deletingId}
      />

      {/* Main Content */}
      <main className="flex-1 flex flex-col overflow-hidden">
        {/* Top bar */}
        <header className="bg-white border-b border-gray-200 px-4 py-3">
          <div className="max-w-4xl mx-auto flex items-center justify-between">
            <h2 className="text-sm font-medium text-gray-900">
              {selectedDocumentId
                ? documents.find((d) => d.document_id === selectedDocumentId)?.title || 'Document'
                : 'All Documents'}
            </h2>
            <div className="flex items-center gap-2 text-xs text-gray-500">
              <span className="flex items-center gap-1">
                <span className={`w-1.5 h-1.5 rounded-full ${backendStatus === 'healthy' ? 'bg-green-500' : 'bg-amber-500'}`} />
                {backendStatus === 'healthy' ? 'Backend connected' : 'Backend degraded'}
              </span>
            </div>
          </div>
        </header>

        {backendStatus === 'degraded' && (
          <div role="status" className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-900">
            Backend is reachable, but Milvus is unavailable. Document and query operations may fail.
          </div>
        )}

        {/* Chat + Sources */}
        <div className="flex-1 flex overflow-hidden">
          {/* Chat area */}
          <div className="flex-1 flex flex-col min-w-0">
            <ChatWindow
              messages={messages}
              isQuerying={isQuerying}
              error={queryError}
              onSend={handleSendQuestion}
              onCitationClick={handleCitationClick}
            />
          </div>

          {/* Sources panel */}
          <aside
            id="sources-panel"
            className="w-full md:w-80 lg:w-96 border-l border-gray-200 bg-white hidden md:flex md:flex-col"
          >
            <div className="p-3 border-b border-gray-200">
              <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                Sources
              </h3>
            </div>
            <SourcesPanel
              answer={messages[messages.length - 1]?.answerData || null}
              highlightedChunkId={highlightedChunkId}
            />
          </aside>
        </div>
      </main>
    </div>
  );
}