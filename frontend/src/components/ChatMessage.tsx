'use client';

import { BrainCircuit, User, AlertCircle, Clock, DollarSign, Zap } from 'lucide-react';
import { type AnswerResponse, formatTime } from '@/lib/api';
import Citation from './Citation';
import { cn } from '@/lib/utils';

interface ChatMessageProps {
  type: 'question' | 'answer';
  content?: string;
  answerData?: AnswerResponse;
  onCitationClick: (index: number) => void;
}

export default function ChatMessage({
  type,
  content,
  answerData,
  onCitationClick,
}: ChatMessageProps) {
  // Question message
  if (type === 'question') {
    return (
      <div className="flex justify-end gap-3 mb-6">
        <div className="max-w-[85%] md:max-w-[70%]">
          <div className="bg-brand-600 text-white rounded-2xl rounded-tr-sm px-4 py-3">
            <p className="text-sm leading-relaxed whitespace-pre-wrap">{content}</p>
          </div>
        </div>
        <div className="flex-shrink-0 w-8 h-8 rounded-full bg-gray-200 flex items-center justify-center">
          <User className="w-4 h-4 text-gray-600" />
        </div>
      </div>
    );
  }

  // Answer message
  const data = answerData!;

  const renderAnswerWithCitations = (answerText: string) => {
    const parts = answerText.split(/(\[\d+\])/);
    return (
      <span className="text-gray-900 leading-relaxed">
        {parts.map((part, i) => {
          const match = part.match(/^\[(\d+)\]$/);
          if (match) {
            const idx = parseInt(match[1]);
            const citation = data.citations.find((c) => c.index === idx);
            return (
              <Citation
                key={i}
                index={idx}
                title={citation?.title}
                onClick={() => onCitationClick(idx)}
              />
            );
          }
          return <span key={i}>{part}</span>;
        })}
      </span>
    );
  };

  return (
    <div className="flex gap-3 mb-6">
      <div className="flex-shrink-0 w-8 h-8 rounded-full bg-brand-600 flex items-center justify-center">
        <BrainCircuit className="w-4 h-4 text-white" />
      </div>
      <div className="flex-1 max-w-[85%] md:max-w-[80%]">
        <div
          className={cn(
            'rounded-2xl rounded-tl-sm px-4 py-3 border',
            data.no_answer
              ? 'bg-amber-50 border-amber-200'
              : 'bg-white border-gray-200 shadow-sm'
          )}
        >
          {/* No-answer notice */}
          {data.no_answer && (
            <div className="flex items-start gap-2 mb-2">
              <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
              <span className="text-xs font-medium text-amber-700">
                No supporting information found
              </span>
            </div>
          )}

          {/* Answer text with citations */}
          <div className="text-sm">{renderAnswerWithCitations(data.answer)}</div>

          {/* Metadata footer */}
          <div className="flex flex-wrap items-center gap-3 mt-3 pt-2 border-t border-gray-100 text-xs text-gray-500">
            <span className="flex items-center gap-1">
              <Clock className="w-3 h-3" />
              {formatTime(data.processing_time_ms)}
            </span>
            {data.token_usage?.total_tokens > 0 && (
              <span className="flex items-center gap-1">
                <Zap className="w-3 h-3" />
                {data.token_usage.total_tokens.toLocaleString()} tokens
              </span>
            )}
            {data.cost_estimate_usd > 0 && (
              <span className="flex items-center gap-1">
                <DollarSign className="w-3 h-3" />${data.cost_estimate_usd.toFixed(6)}
              </span>
            )}
            {data.llm_model && (
              <span className="font-mono text-[10px] bg-gray-100 px-1.5 py-0.5 rounded">
                {data.llm_model}
              </span>
            )}
            <span
              className={cn(
                'text-[10px] px-1.5 py-0.5 rounded font-medium',
                data.reranker_used
                  ? 'bg-purple-100 text-purple-700'
                  : 'bg-gray-100 text-gray-500'
              )}
            >
              {data.reranker_used ? 'Reranked' : 'No reranker'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}