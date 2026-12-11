'use client';

import { useState, useRef, useEffect } from 'react';
import { Send, Loader2 } from 'lucide-react';

interface ChatInputProps {
  onSend: (question: string) => void;
  disabled?: boolean;
  isQuerying?: boolean;
}

export default function ChatInput({ onSend, disabled, isQuerying }: ChatInputProps) {
  const [question, setQuestion] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 150)}px`;
    }
  }, [question]);

  const handleSend = () => {
    if (!question.trim() || disabled || isQuerying) return;
    onSend(question.trim());
    setQuestion('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
    // Shift+Enter inserts newline naturally
  };

  return (
    <div className="border-t border-gray-200 bg-white p-4">
      <div className="flex items-end gap-3">
        <textarea
          ref={textareaRef}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question about your documents..."
          className="flex-1 resize-none input min-h-[44px] max-h-[150px] py-3"
          rows={1}
          disabled={disabled || isQuerying}
        />
        <button
          onClick={handleSend}
          disabled={!question.trim() || disabled || isQuerying}
          className="btn-primary px-5 py-3 flex-shrink-0"
          title="Send (Enter)"
        >
          {isQuerying ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Send className="w-4 h-4" />
          )}
        </button>
      </div>
      <p className="text-xs text-gray-400 mt-2">
        Press <kbd className="px-1 bg-gray-100 rounded">Enter</kbd> to send ·{' '}
        <kbd className="px-1 bg-gray-100 rounded">Shift+Enter</kbd> for new line
      </p>
    </div>
  );
}