import type {
  DocumentRecord,
  IndexSettings,
  SettingsMismatch,
} from '../types';

interface DocumentListProps {
  documents: DocumentRecord[];
  totalChunks: number;
  indexSettings: IndexSettings | null;
  settingsMismatch: SettingsMismatch | null;
  isLoading: boolean;
  isBusy: boolean;
  deletingId: string | null;
  isClearing: boolean;
  loadError: string | null;
  onRetry: () => void;
  onDelete: (doc: DocumentRecord) => void;
  onClearAll: () => void;
}

export function DocumentList({
  documents,
  totalChunks,
  indexSettings,
  settingsMismatch,
  isLoading,
  isBusy,
  deletingId,
  isClearing,
  loadError,
  onRetry,
  onDelete,
  onClearAll,
}: DocumentListProps) {
  return (
    <section className="card" aria-labelledby="docs-heading">
      <div className="section-header">
        <h2 id="docs-heading">Indexed Documents</h2>
        {!isLoading && !loadError && (
          <span className="badge" aria-live="polite">
            {documents.length} {documents.length === 1 ? 'doc' : 'docs'} ·{' '}
            {totalChunks} {totalChunks === 1 ? 'chunk' : 'chunks'}
          </span>
        )}
      </div>

      {settingsMismatch?.required && (
        <div className="alert alert-warning" role="alert">
          <strong>Re-indexing required</strong>
          <p className="small">
            Settings changed: {settingsMismatch.changes.join(', ')}. Clear the
            old index before uploading or asking questions.
          </p>
          <button
            type="button"
            className="btn btn-danger btn-small"
            disabled={isBusy}
            onClick={onClearAll}
          >
            {isClearing ? 'Clearing…' : 'Clear All & Reset Index'}
          </button>
        </div>
      )}

      {isLoading && (
        <p className="muted" role="status" aria-live="polite">
          Loading documents…
        </p>
      )}

      {!isLoading && loadError && (
        <div className="alert alert-error" role="alert">
          <p>{loadError}</p>
          <button
            type="button"
            className="btn btn-secondary btn-small"
            disabled={isBusy}
            onClick={onRetry}
          >
            Retry
          </button>
        </div>
      )}

      {!isLoading && !loadError && documents.length === 0 && (
        <div className="empty-state">
          <p>No documents uploaded yet.</p>
          <p className="muted small">
            Upload a PDF or TXT file above to start asking questions.
          </p>
        </div>
      )}

      {!isLoading && !loadError && documents.length > 0 && (
        <>
          <ul className="doc-list">
            {documents.map((doc) => {
              const isDeletingThis = deletingId === doc.id;
              return (
                <li key={doc.id} className="doc-item">
                  <div className="doc-meta">
                    <span className="doc-name">{doc.filename}</span>
                    <span className="muted small">
                      {doc.chunkCount} {doc.chunkCount === 1 ? 'chunk' : 'chunks'}{' '}
                      · {formatSize(doc.sizeBytes)}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-danger btn-small"
                    disabled={isBusy}
                    onClick={() => onDelete(doc)}
                    aria-label={`Delete ${doc.filename}`}
                  >
                    {isDeletingThis ? 'Deleting…' : 'Delete'}
                  </button>
                </li>
              );
            })}
          </ul>

          {documents.length > 1 && !settingsMismatch?.required && (
            <button
              type="button"
              className="btn btn-secondary btn-small clear-btn"
              disabled={isBusy}
              onClick={onClearAll}
            >
              {isClearing ? 'Clearing…' : 'Clear All Documents'}
            </button>
          )}
        </>
      )}

      {indexSettings && (
        <p className="index-meta muted small">
          Index: {indexSettings.embeddingModel} ({indexSettings.embeddingDimensions}{' '}
          dims) · chunk {indexSettings.chunkSize} / overlap{' '}
          {indexSettings.chunkOverlap}
        </p>
      )}
    </section>
  );
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
