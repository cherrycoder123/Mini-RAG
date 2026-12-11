'use client';

import { FileText } from 'lucide-react';
import { type RetrievedChunk } from '@/lib/api';
import { cn } from '@/lib/utils';

interface SourceChunkCardProps {
  chunk: RetrievedChunk;
  citationIndex?: number;
  highlighted?: boolean;
}

export default function SourceChunkCard({
  chunk,
  citationIndex,
  highlighted,
}: SourceChunkCardProps) {
  return (
    <div
      className={cn(
        'rounded-lg border p-3 transition-colors',
        highlighted ? 'border-brand-500 bg-brand-50' : 'border-gray-200 bg-white'
      )}
      id={`source-chunk-${chunk.chunk_id}`}
    >
      {/* Header row */}
      <div className="flex items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2 min-w-0">
          {citationIndex !== undefined && (
            <span className="inline-flex items-center justify-center min-w-[20px] h-5 px-1 text-xs font-semibold text-brand-700 bg-brand-100 rounded border border-brand-300 flex-shrink-0">
              {citationIndex}
            </span>
          )}
          <span className="text-xs font-medium text-gray-900 truncate">
            {chunk.metadata.title}
          </span>
          {chunk.metadata.page_number && (
            <span className="text-xs text-gray-500 flex-shrink-0">
              p.{chunk.metadata.page_number}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 flex-shrink-0">
          {/* Rerank score (purple) */}
          {chunk.rerank_score !== undefined && chunk.rerank_score !== null && (
            <span
              className="text-[10px] font-mono text-purple-700 bg-purple-50 border border-purple-200 px-1.5 py-0.5 rounded"
              title="Cohere reranker relevance score"
            >
              rerank {chunk.rerank_score.toFixed(3)}
            </span>
          )}
          {/* Vector score (blue) */}
          <span
            className="text-[10px] font-mono text-blue-700 bg-blue-50 border border-blue-200 px-1.5 py-0.5 rounded"
            title="Vector similarity score (cosine)"
          >
            vec {chunk.vector_score.toFixed(3)}
          </span>
        </div>
      </div>

      {/* Chunk text */}
      <p className="text-xs text-gray-700 leading-relaxed whitespace-pre-wrap line-clamp-6">
        {chunk.text}
      </p>

      {/* Footer metadata */}
      <div className="flex items-center gap-2 mt-2 text-[10px] text-gray-400">
        <FileText className="w-3 h-3" />
        <span className="font-mono">{chunk.chunk_id}</span>
        <span>•</span>
        <span>chunk #{chunk.metadata.chunk_index}</span>
        {chunk.metadata.section && (
          <>
            <span>•</span>
            <span>{chunk.metadata.section}</span>
          </>
        )}
      </div>
    </div>
  );
}