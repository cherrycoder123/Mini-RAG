'use client';

import { BrainCircuit, RefreshCw } from 'lucide-react';
import DocumentUpload from './DocumentUpload';
import DocumentList from './DocumentList';
import { type DocumentResponse } from '@/lib/api';

interface SidebarProps {
  documents: DocumentResponse[];
  selectedDocumentId: string | null;
  onSelectDocument: (id: string | null) => void;
  onDeleteDocument: (id: string) => void;
  onUploadSuccess: (doc: DocumentResponse) => void;
  onRefresh: () => void;
  isRefreshing: boolean;
  deletingId: string | null;
}

export default function Sidebar({
  documents,
  selectedDocumentId,
  onSelectDocument,
  onDeleteDocument,
  onUploadSuccess,
  onRefresh,
  isRefreshing,
  deletingId,
}: SidebarProps) {
  return (
    <aside className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center gap-3 p-4 border-b border-gray-200">
        <div className="p-2 bg-brand-600 rounded-lg">
          <BrainCircuit className="w-5 h-5 text-white" />
        </div>
        <div className="flex-1">
          <h1 className="text-lg font-bold text-gray-900">Mini RAG</h1>
          <p className="text-xs text-gray-500">AI Document Assistant</p>
        </div>
        <button
          onClick={onRefresh}
          disabled={isRefreshing}
          className="p-2 text-gray-400 hover:text-gray-600 hover:bg-gray-100 rounded-lg transition-colors disabled:opacity-50"
          title="Refresh documents"
        >
          <RefreshCw className={`w-4 h-4 ${isRefreshing ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {/* Upload */}
      <div className="p-4 border-b border-gray-200">
        <DocumentUpload onUploadSuccess={onUploadSuccess} />
      </div>

      {/* Document List */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Documents ({documents.length})
          </h2>
          {selectedDocumentId && (
            <button
              onClick={() => onSelectDocument(null)}
              className="text-xs text-brand-600 hover:text-brand-700"
            >
              Clear filter
            </button>
          )}
        </div>
        <DocumentList
          documents={documents}
          selectedDocumentId={selectedDocumentId}
          onSelectDocument={onSelectDocument}
          onDeleteDocument={onDeleteDocument}
          deletingId={deletingId}
        />
        {selectedDocumentId && (
          <p className="text-xs text-gray-500 mt-3 p-2 bg-blue-50 rounded-lg">
            Questions will search only the selected document.
          </p>
        )}
      </div>
    </aside>
  );
}