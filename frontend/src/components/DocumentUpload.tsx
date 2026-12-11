'use client';

import { useState } from 'react';
import { Upload, FileText, Loader2, CheckCircle, AlertCircle } from 'lucide-react';
import { uploadTextDocument, uploadPDFDocument, type DocumentResponse } from '@/lib/api';
import { cn } from '@/lib/utils';

type UploadSource = 'text' | 'pdf';

interface UploadStatus {
  state: 'idle' | 'processing' | 'success' | 'error';
  message: string;
  document?: DocumentResponse;
}

interface DocumentUploadProps {
  onUploadSuccess: (doc: DocumentResponse) => void;
}

export default function DocumentUpload({ onUploadSuccess }: DocumentUploadProps) {
  const [modalOpen, setModalOpen] = useState<UploadSource | null>(null);
  const [uploadSource, setUploadSource] = useState<UploadSource | null>(null);
  const [docTitle, setDocTitle] = useState('');
  const [docText, setDocText] = useState('');
  const [pdfFile, setPdfFile] = useState<File | null>(null);
  const [status, setStatus] = useState<UploadStatus>({ state: 'idle', message: '' });
  const [isSubmitting, setIsSubmitting] = useState(false);

  const openModal = (source: UploadSource) => {
    setUploadSource(source);
    setModalOpen(source);
    setStatus({ state: 'idle', message: '' });
    setDocTitle('');
    setDocText('');
    setPdfFile(null);
  };

  const closeModal = () => {
    setModalOpen(null);
    setUploadSource(null);
    setStatus({ state: 'idle', message: '' });
    setDocTitle('');
    setDocText('');
    setPdfFile(null);
  };

  const handleSubmit = async () => {
    if (!uploadSource) return;

    if (!docTitle.trim()) {
      setStatus({ state: 'error', message: 'Please enter a document title' });
      return;
    }

    // Prevent duplicate submissions
    if (isSubmitting) return;
    setIsSubmitting(true);

    try {
      let response: DocumentResponse;

      if (uploadSource === 'text') {
        if (!docText.trim()) {
          setStatus({ state: 'error', message: 'Please enter document text' });
          setIsSubmitting(false);
          return;
        }
        response = await uploadTextDocument(docTitle, docText);
      } else {
        if (!pdfFile) {
          setStatus({ state: 'error', message: 'Please select a PDF file' });
          setIsSubmitting(false);
          return;
        }
        response = await uploadPDFDocument(docTitle, pdfFile);
      }

      setStatus({ state: 'success', message: response.message, document: response });
      onUploadSuccess(response);

      // Close modal after short delay
      setTimeout(() => closeModal(), 1500);
    } catch (error) {
      setStatus({
        state: 'error',
        message: error instanceof Error ? error.message : 'Upload failed',
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="space-y-3">
      {/* Upload Buttons */}
      <div className="grid grid-cols-2 gap-2">
        <button
          onClick={() => openModal('pdf')}
          className="flex flex-col items-center gap-2 p-4 rounded-lg border-2 border-dashed border-gray-300 hover:border-brand-500 hover:bg-brand-50 transition-colors"
        >
          <Upload className="w-5 h-5 text-gray-400" />
          <span className="text-xs font-medium text-gray-700">Upload PDF</span>
        </button>
        <button
          onClick={() => openModal('text')}
          className="flex flex-col items-center gap-2 p-4 rounded-lg border-2 border-dashed border-gray-300 hover:border-brand-500 hover:bg-brand-50 transition-colors"
        >
          <FileText className="w-5 h-5 text-gray-400" />
          <span className="text-xs font-medium text-gray-700">Paste Text</span>
        </button>
      </div>

      {/* Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 bg-black bg-opacity-50 z-50 flex items-center justify-center p-4"
          onClick={closeModal}
        >
          <div
            className="bg-white rounded-xl shadow-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Header */}
            <div className="flex items-center justify-between p-5 border-b border-gray-200">
              <h3 className="text-lg font-semibold text-gray-900">
                {uploadSource === 'pdf' ? 'Upload PDF Document' : 'Paste Document Text'}
              </h3>
              <button
                onClick={closeModal}
                className="text-gray-400 hover:text-gray-600 text-xl leading-none"
              >
                ×
              </button>
            </div>

            {/* Body */}
            <div className="p-5 space-y-4">
              {/* Title Input */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1.5">
                  Document Title <span className="text-red-500">*</span>
                </label>
                <input
                  type="text"
                  value={docTitle}
                  onChange={(e) => setDocTitle(e.target.value)}
                  placeholder="e.g., Company Policy, Research Paper..."
                  className="input"
                  maxLength={200}
                />
              </div>

              {/* PDF Upload or Text Area */}
              {uploadSource === 'pdf' ? (
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1.5">
                    PDF File <span className="text-red-500">*</span>
                  </label>
                  <div
                    className={cn(
                      'border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors',
                      pdfFile
                        ? 'border-green-400 bg-green-50'
                        : 'border-gray-300 hover:border-brand-400'
                    )}
                    onClick={() => document.getElementById('pdf-file-input')?.click()}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      const file = e.dataTransfer.files[0];
                      if (file?.type === 'application/pdf') {
                        setPdfFile(file);
                      } else {
                        setStatus({ state: 'error', message: 'Please select a valid PDF file' });
                      }
                    }}
                  >
                    <input
                      id="pdf-file-input"
                      type="file"
                      accept=".pdf,application/pdf"
                      className="hidden"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) {
                          if (file.type === 'application/pdf') {
                            setPdfFile(file);
                            setStatus({ state: 'idle', message: '' });
                          } else {
                            setStatus({ state: 'error', message: 'Please select a valid PDF file' });
                          }
                        }
                      }}
                    />
                    <Upload className="w-8 h-8 mx-auto text-gray-400 mb-2" />
                    {pdfFile ? (
                      <>
                        <p className="text-sm font-medium text-gray-900">{pdfFile.name}</p>
                        <p className="text-xs text-gray-500">
                          {(pdfFile.size / 1024).toFixed(1)} KB
                        </p>
                      </>
                    ) : (
                      <>
                        <p className="text-sm font-medium text-gray-700">
                          Click or drag & drop PDF here
                        </p>
                        <p className="text-xs text-gray-500 mt-1">Maximum 10MB</p>
                      </>
                    )}
                  </div>
                </div>
              ) : (
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1.5">
                    Document Text <span className="text-red-500">*</span>
                  </label>
                  <textarea
                    value={docText}
                    onChange={(e) => setDocText(e.target.value)}
                    placeholder="Paste your document text here..."
                    className="textarea min-h-[240px]"
                    rows={12}
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    {docText.length.toLocaleString()} characters
                  </p>
                </div>
              )}

              {/* Status Message */}
              {status.state !== 'idle' && (
                <div
                  className={cn(
                    'p-3 rounded-lg flex items-start gap-2 text-sm',
                    status.state === 'success' &&
                      'bg-green-50 border border-green-200 text-green-800',
                    status.state === 'error' && 'bg-red-50 border border-red-200 text-red-800',
                    status.state === 'processing' &&
                      'bg-blue-50 border border-blue-200 text-blue-800'
                  )}
                >
                  {status.state === 'success' && (
                    <CheckCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  )}
                  {status.state === 'error' && (
                    <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  )}
                  {status.state === 'processing' && (
                    <Loader2 className="w-4 h-4 animate-spin flex-shrink-0 mt-0.5" />
                  )}
                  <div className="flex-1">
                    <p>{status.message}</p>
                    {status.document && (
                      <p className="text-xs mt-1 opacity-80">
                        Document ID: {status.document.document_id} • {status.document.total_chunks}{' '}
                        chunks created
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Footer */}
            <div className="flex items-center justify-end gap-3 p-5 border-t border-gray-200">
              <button onClick={closeModal} className="btn-secondary" disabled={isSubmitting}>
                Cancel
              </button>
              <button
                onClick={handleSubmit}
                disabled={isSubmitting || status.state === 'processing'}
                className="btn-primary"
              >
                {isSubmitting || status.state === 'processing' ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin mr-2" />
                    Processing...
                  </>
                ) : (
                  'Upload & Index'
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}