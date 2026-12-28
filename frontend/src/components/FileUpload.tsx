import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react';

interface FileUploadProps {
  disabled: boolean;
  isUploading: boolean;
  clearErrorToken: number;
  onUpload: (file: File) => Promise<void>;
}

const MAX_CLIENT_BYTES = 10 * 1024 * 1024; // Matches default backend MAX_FILE_SIZE_BYTES

export function FileUpload({
  disabled,
  isUploading,
  clearErrorToken,
  onUpload,
}: FileUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    setLocalError(null);
  }, [clearErrorToken]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    setLocalError(null);
    const file = event.target.files?.[0] ?? null;
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const lower = file.name.toLowerCase();
    if (!lower.endsWith('.pdf') && !lower.endsWith('.txt')) {
      setSelectedFile(null);
      setLocalError('Please choose a .pdf or .txt file.');
      event.target.value = '';
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setLocalError('The selected file is empty.');
      event.target.value = '';
      return;
    }

    if (file.size > MAX_CLIENT_BYTES) {
      setSelectedFile(null);
      setLocalError('File exceeds the 10 MB upload limit.');
      event.target.value = '';
      return;
    }

    setSelectedFile(file);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedFile || disabled) {
      return;
    }

    setLocalError(null);
    try {
      await onUpload(selectedFile);
      setSelectedFile(null);
      if (inputRef.current) {
        inputRef.current.value = '';
      }
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : 'Upload failed.');
    }
  }

  return (
    <section className="card" aria-labelledby="upload-heading">
      <h2 id="upload-heading">Upload Document</h2>
      <p className="muted small">
        Add a <code>.pdf</code> or <code>.txt</code> file (up to 10 MB). Scanned
        image-only PDFs are rejected.
      </p>

      <form className="upload-form" onSubmit={handleSubmit} noValidate>
        <label htmlFor="doc-file-input" className="field-label">
          Choose file
        </label>
        <input
          ref={inputRef}
          id="doc-file-input"
          type="file"
          accept=".pdf,.txt,application/pdf,text/plain"
          onChange={handleFileChange}
          disabled={disabled}
          className="file-input"
        />

        {selectedFile && (
          <p className="selected-file small">
            Selected: <strong>{selectedFile.name}</strong> (
            {formatBytes(selectedFile.size)})
          </p>
        )}

        {localError && (
          <div className="alert alert-error" role="alert">
            {localError}
          </div>
        )}

        <button
          type="submit"
          className="btn btn-primary"
          disabled={disabled || !selectedFile}
        >
          {isUploading ? 'Uploading & Embedding…' : 'Upload & Index'}
        </button>
      </form>
    </section>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
