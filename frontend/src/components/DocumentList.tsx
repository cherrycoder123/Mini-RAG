'use client';

import { FileText, Trash2, Loader2, CheckCircle, AlertCircle } from 'lucide-react';
import { type DocumentResponse } from '@/lib/api';
import { cn } from '@/lib/utils';

interface DocumentListProps {
  documents: DocumentResponse[];
  selectedDocumentId: string | null;
  onSelectDocument: (id: string | null) => void;
  onDeleteDocument: (id: string) => void;
  deletingId: string | null;
}

export default function DocumentList({
  documents,
  selectedDocumentId,
  onSelectDocument,
  onDeleteDocument,
  deletingId,
}: DocumentListProps) {
  if (documents.length === 0) {
    return (
      <div className="text-center py-6">
        <FileText className="w-8 h-8 mx-auto text-gray-300 mb-2" />
        <p className="text-xs text-gray-500">No documents uploaded yet</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {documents.map((doc) => {
        const isSelected = selectedDocumentId === doc.document_id;
        const isDeleting = deletingId === doc.document_id;

        return (
          <div
            key={doc.document_id}
            className={cn(
              'group relative rounded-lg border p-3 cursor-pointer transition-colors',
              isSelected
                ? 'border-brand-500 bg-brand-50'
                : 'border-gray-200 hover:border-gray-300 bg-white'
            )}
            onClick={() => onSelectDocument(isSelected ? null : doc.document_id)}
          >
            <div className="flex items-start gap-2">
              <FileText
                className={cn(
                  'w-4 h-4 mt-0.5 flex-shrink-0',
                  isSelected ? 'text-brand-600' : 'text-gray-400'
                )}
              />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-gray-900 truncate">{doc.title}</p>
                <div className="flex items-center gap-2 mt-1">
                  <span className="text-xs text-gray-500">
                    {doc.total_chunks} chunks
                  </span>
                  <span
                    className={cn(
                      'inline-flex items-center gap-1 text-xs',
                      doc.status === 'success' ? 'text-green-600' : 'text-gray-400'
                    )}
                  >
                    {doc.status === 'success' && <CheckCircle className="w-3 h-3" />}
                    {doc.status !== 'success' && <AlertCircle className="w-3 h-3" />}
                    {doc.status}
                  </span>
                </div>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  if (confirm(`Delete "${doc.title}"? This cannot be undone.`)) {
                    onDeleteDocument(doc.document_id);
                  }
                }}
                disabled={isDeleting}
                className="opacity-0 group-hover:opacity-100 transition-opacity text-gray-400 hover:text-red-600 disabled:opacity-50"
                title="Delete document"
              >
                {isDeleting ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Trash2 className="w-4 h-4" />
                )}
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
}