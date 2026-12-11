'use client';

import { useRef, useEffect } from 'react';
import { Sparkles, Loader2 } from 'lucide-react';
import ChatMessage from './ChatMessage';
import ChatInput from './ChatInput';
import { type AnswerResponse } from '@/lib/api';

export interface ChatTurn {
  type: 'question' | 'answer';
  content?: string;
  answerData?: AnswerResponse;
}

interface ChatWindowProps {
  messages: ChatTurn[];
  isQuerying: boolean;
  error: string | null;
  onSend: (question: string) => void;
  onCitationClick: (index: number) => void;
}

export default function ChatWindow({
  messages,
  isQuerying,
  error,
  onSend,
  onCitationClick,
}: ChatWindowProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isQuerying]);

  return (
    <div className="flex flex-col h-full">
      {/* Messages area */}
      <div className="flex-1 overflow-y-auto p-6">
        {/* Welcome empty state */}
        {messages.length === 0 && !isQuerying && (
          <div className="flex flex-col items-center justify-center h-full text-center">
            <div className="p-4 bg-brand-50 rounded-2xl mb-4">
              <Sparkles className="w-10 h-10 text-brand-600" />
            </div>
            <h2 className="text-xl font-semibold text-gray-900 mb-2">
              Welcome to Mini RAG
            </h2>
            <p className="text-sm text-gray-500 max-w-md">
              Upload documents using the sidebar, then ask questions about their
              content. Answers include inline citations to the exact source text.
            </p>
            <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-3 max-w-lg w-full">
              {[
                'What is the refund policy?',
                'Summarize the key points',
                'Who are the main people mentioned?',
              ].map((suggestion) => (
                <button
                  key={suggestion}
                  onClick={() => onSend(suggestion)}
                  className="p-3 text-xs text-gray-600 bg-white border border-gray-200 rounded-lg hover:border-brand-400 hover:bg-brand-50 transition-colors text-left"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Chat messages */}
        {messages.map((message, idx) => (
          <ChatMessage
            key={idx}
            type={message.type}
            content={message.content}
            answerData={message.answerData}
            onCitationClick={onCitationClick}
          />
        ))}

        {/* Loading indicator */}
        {isQuerying && (
          <div className="flex gap-3 mb-6">
            <div className="flex-shrink-0 w-8 h-8 rounded-full bg-brand-600 flex items-center justify-center">
              <Loader2 className="w-4 h-4 text-white animate-spin" />
            </div>
            <div className="bg-white border border-gray-200 rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm">
              <p className="text-sm text-gray-500">
                Searching documents, reranking, and generating answer...
              </p>
            </div>
          </div>
        )}

        {/* Error message */}
        {error && (
          <div className="mx-auto max-w-md p-4 bg-red-50 border border-red-200 rounded-lg text-center">
            <p className="text-sm text-red-700">{error}</p>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <ChatInput onSend={onSend} isQuerying={isQuerying} />
    </div>
  );
}