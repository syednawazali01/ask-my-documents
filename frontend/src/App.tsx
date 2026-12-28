import { useCallback, useEffect, useState } from 'react';
import {
  askQuestion,
  clearAllDocuments,
  deleteDocument,
  listDocuments,
  uploadDocument,
} from './api/client';
import { AskPanel } from './components/AskPanel';
import { DocumentList } from './components/DocumentList';
import { FileUpload } from './components/FileUpload';
import type {
  AskResponse,
  DocumentRecord,
  IndexSettings,
  SettingsMismatch,
} from './types';

export default function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [indexSettings, setIndexSettings] = useState<IndexSettings | null>(null);
  const [settingsMismatch, setSettingsMismatch] =
    useState<SettingsMismatch | null>(null);

  const [isLoadingDocs, setIsLoadingDocs] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [clearErrorToken, setClearErrorToken] = useState(0);

  const [isUploading, setIsUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [isClearing, setIsClearing] = useState(false);
  const [isAsking, setIsAsking] = useState(false);

  const [askError, setAskError] = useState<string | null>(null);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);

  const isBusy = isUploading || deletingId !== null || isClearing || isAsking;

  const refreshDocuments = useCallback(async () => {
    setIsLoadingDocs(true);
    setLoadError(null);
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
      setTotalChunks(data.totalChunks);
      setIndexSettings(data.indexSettings);
      setSettingsMismatch(data.settingsMismatch);
    } catch (err) {
      setLoadError(
        err instanceof Error
          ? err.message
          : 'Could not reach the backend server.',
      );
    } finally {
      setIsLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  async function handleUpload(file: File) {
    setIsUploading(true);
    setActionError(null);
    setSuccessMessage(null);
    try {
      const res = await uploadDocument(file);
      const count = res.document.chunkCount;
      setSuccessMessage(
        `Indexed "${res.document.filename}" (${count} ${count === 1 ? 'chunk' : 'chunks'}).`,
      );
      await refreshDocuments();
    } finally {
      setIsUploading(false);
    }
  }

  async function handleDelete(doc: DocumentRecord) {
    setDeletingId(doc.id);
    setActionError(null);
    setSuccessMessage(null);
    try {
      await deleteDocument(doc.id);
      setSuccessMessage(`Deleted "${doc.filename}".`);
      setClearErrorToken((n) => n + 1);
      setAskResult(null);
      await refreshDocuments();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Delete failed.');
    } finally {
      setDeletingId(null);
    }
  }

  async function handleClearAll() {
    setIsClearing(true);
    setActionError(null);
    setSuccessMessage(null);
    try {
      await clearAllDocuments();
      setSuccessMessage('Cleared all documents and reset the index.');
      setClearErrorToken((n) => n + 1);
      setAskResult(null);
      await refreshDocuments();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : 'Failed to clear documents.',
      );
    } finally {
      setIsClearing(false);
    }
  }

  async function handleAsk(question: string) {
    setIsAsking(true);
    setAskError(null);
    setActionError(null);
    setSuccessMessage(null);
    try {
      const response = await askQuestion(question);
      setAskResult(response);
    } catch (err) {
      setAskResult(null);
      setAskError(
        err instanceof Error ? err.message : 'Failed to get an answer.',
      );
    } finally {
      setIsAsking(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Ask My Documents</h1>
          <p className="muted">
            Upload PDF or TXT files and get grounded answers with source chunks
            and similarity scores.
          </p>
        </div>
      </header>

      <main className="app-main">
        {actionError && (
          <div className="alert alert-error banner" role="alert">
            {actionError}
          </div>
        )}

        {successMessage && (
          <div className="alert alert-success banner" role="status" aria-live="polite">
            {successMessage}
          </div>
        )}

        <div className="workspace-grid">
          <div className="sidebar-column">
            <FileUpload
              disabled={isBusy || Boolean(settingsMismatch?.required)}
              isUploading={isUploading}
              clearErrorToken={clearErrorToken}
              onUpload={handleUpload}
            />
            <DocumentList
              documents={documents}
              totalChunks={totalChunks}
              indexSettings={indexSettings}
              settingsMismatch={settingsMismatch}
              isLoading={isLoadingDocs}
              isBusy={isBusy}
              deletingId={deletingId}
              isClearing={isClearing}
              loadError={loadError}
              onRetry={() => void refreshDocuments()}
              onDelete={(doc) => void handleDelete(doc)}
              onClearAll={() => void handleClearAll()}
            />
          </div>

          <div className="main-column">
            <AskPanel
              hasDocuments={documents.length > 0}
              hasMismatch={Boolean(settingsMismatch?.required)}
              disabled={isBusy}
              isAsking={isAsking}
              askError={askError}
              result={askResult}
              onAsk={handleAsk}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
