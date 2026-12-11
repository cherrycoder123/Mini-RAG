'use client';

import { FileSearch, Layers } from 'lucide-react';
import { type AnswerResponse } from '@/lib/api';
import SourceChunkCard from './SourceChunkCard';

interface SourcesPanelProps {
  answer: AnswerResponse | null;
  highlightedChunkId: string | null;
}

export default function SourcesPanel({ answer, highlightedChunkId }: SourcesPanelProps) {
  // Empty state
  if (!answer) {
    return (
      <div className="flex flex-col items-center justify-center h-full p-8 text-center">
        <div className="p-4 bg-gray-100 rounded-2xl mb-4">
          <FileSearch className="w-8 h-8 text-gray-400" />
        </div>
        <h3 className="text-sm font-medium text-gray-700 mb-1">No sources yet</h3>
        <p className="text-xs text-gray-500 max-w-[220px]">
          Retrieved and reranked chunks will appear here after your first question.
        </p>
      </div>
    );
  }

  // Build citation index -> chunk_id mapping
  const citationMap = new Map<number, string>();
  answer.citations.forEach((c) => citationMap.set(c.index, c.chunk_id));

  // Map chunk_id -> citation index (reverse lookup for display)
  const chunkIdToCitation = new Map<string, number>();
  answer.citations.forEach((c) => chunkIdToCitation.set(c.chunk_id, c.index));

  return (
    <div className="h-full overflow-y-auto">
      {/* Citations summary */}
      {answer.citations.length > 0 && (
        <div className="p-4 border-b border-gray-200">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
            Citations Used ({answer.citations.length})
          </h3>
          <div className="flex flex-wrap gap-1.5">
            {answer.citations.map((citation) => (
              <button
                key={citation.index}
                onClick={() => {
                  // Highlight the corresponding reranked chunk
                  const el = document.getElementById(`reranked-${citation.chunk_id}`);
                  el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }}
                className="px-2 py-1 bg-brand-50 text-brand-700 border border-brand-200 rounded text-xs font-medium hover:bg-brand-100 transition-colors"
                title={`${citation.title}${citation.page_number ? ` (p.${citation.page_number})` : ''}`}
              >
                [{citation.index}] {citation.title}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Reranked chunks (used for answer) */}
      <div className="p-4 border-b border-gray-200">
        <div className="flex items-center gap-2 mb-3">
          <Layers className="w-4 h-4 text-purple-600" />
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Reranked Chunks ({answer.reranked_chunks.length})
          </h3>
          <span className="text-[10px] text-purple-600 bg-purple-50 border border-purple-200 px-1.5 py-0.5 rounded">
            sent to LLM
          </span>
        </div>
        <div className="space-y-2">
          {answer.reranked_chunks.length === 0 ? (
            <p className="text-xs text-gray-400">No reranked chunks.</p>
          ) : (
            answer.reranked_chunks.map((chunk) => (
              <div key={chunk.chunk_id} id={`reranked-${chunk.chunk_id}`}>
                <SourceChunkCard
                  chunk={chunk}
                  citationIndex={chunkIdToCitation.get(chunk.chunk_id)}
                  highlighted={highlightedChunkId === chunk.chunk_id}
                />
              </div>
            ))
          )}
        </div>
      </div>

      {/* Retrieved chunks (raw vector search) */}
      <div className="p-4">
        <div className="flex items-center gap-2 mb-3">
          <FileSearch className="w-4 h-4 text-blue-600" />
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Retrieved Chunks ({answer.retrieved_chunks.length})
          </h3>
          <span className="text-[10px] text-blue-600 bg-blue-50 border border-blue-200 px-1.5 py-0.5 rounded">
            vector search
          </span>
        </div>
        <div className="space-y-2">
          {answer.retrieved_chunks.length === 0 ? (
            <p className="text-xs text-gray-400">No retrieved chunks.</p>
          ) : (
            answer.retrieved_chunks.map((chunk) => (
              <SourceChunkCard
                key={chunk.chunk_id}
                chunk={chunk}
                highlighted={highlightedChunkId === chunk.chunk_id}
              />
            ))
          )}
        </div>
      </div>
    </div>
  );
}