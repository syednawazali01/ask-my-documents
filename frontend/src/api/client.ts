import type {
  AskResponse,
  DocumentsResponse,
  UploadDocumentResponse,
} from '../types';

/**
 * Extracts a readable message from the backend's consistent JSON error shape.
 */
async function readErrorMessage(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { message?: string | string[] };
    if (Array.isArray(data.message)) {
      return data.message.join(' ');
    }
    if (typeof data.message === 'string' && data.message.trim().length > 0) {
      return data.message;
    }
  } catch {
    // Fall back to HTTP status text if body isn't JSON.
  }
  return `Request failed (${response.status} ${response.statusText || 'Error'}).`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }
  return (await response.json()) as T;
}

export function listDocuments(): Promise<DocumentsResponse> {
  return requestJson<DocumentsResponse>('/api/documents');
}

export function uploadDocument(file: File): Promise<UploadDocumentResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return requestJson<UploadDocumentResponse>('/api/documents/upload', {
    method: 'POST',
    body: formData,
  });
}

export function deleteDocument(id: string): Promise<{ deleted: boolean }> {
  return requestJson<{ deleted: boolean }>(
    `/api/documents/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
  );
}

export function clearAllDocuments(): Promise<{ cleared: boolean }> {
  return requestJson<{ cleared: boolean }>('/api/documents', {
    method: 'DELETE',
  });
}

export function askQuestion(question: string): Promise<AskResponse> {
  return requestJson<AskResponse>('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
}
