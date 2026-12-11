'use client';

import { Loader2 } from 'lucide-react';

interface LoadingStateProps {
  message?: string;
  fullPage?: boolean;
}

export default function LoadingState({ message = 'Loading...', fullPage = false }: LoadingStateProps) {
  return (
    <div className={`flex flex-col items-center justify-center gap-3 ${fullPage ? 'min-h-screen' : 'py-12'}`}>
      <Loader2 className="w-8 h-8 animate-spin text-brand-600" />
      <p className="text-sm text-gray-500">{message}</p>
    </div>
  );
}