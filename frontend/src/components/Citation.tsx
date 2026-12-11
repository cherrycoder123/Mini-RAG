'use client';

interface CitationProps {
  index: number;
  title?: string;
  onClick: () => void;
}

export default function Citation({ index, title, onClick }: CitationProps) {
  return (
    <sup
      onClick={onClick}
      className="inline-flex items-center justify-center min-w-[20px] h-5 px-1 text-xs font-semibold text-brand-700 bg-brand-100 rounded border border-brand-300 mx-0.5 cursor-pointer hover:bg-brand-200 transition-colors align-super"
      title={title ? `Source: ${title}` : 'View source'}
    >
      {index}
    </sup>
  );
}