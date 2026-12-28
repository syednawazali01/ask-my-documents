export interface IndexSettings {
  embeddingModel: string;
  embeddingDimensions: number;
  chunkSize: number;
  chunkOverlap: number;
}

export interface SettingsMismatch {
  required: boolean;
  changes: string[];
  stored: IndexSettings;
  current: IndexSettings;
}

export interface DocumentRecord {
  id: string;
  filename: string;
  mimeType: string;
  sizeBytes: number;
  contentHash: string;
  chunkCount: number;
  uploadedAt: string;
}

export interface DocumentsResponse {
  indexSettings: IndexSettings;
  settingsMismatch: SettingsMismatch | null;
  totalChunks: number;
  documents: DocumentRecord[];
}

export interface UploadDocumentResponse {
  document: DocumentRecord;
  indexSettings: IndexSettings;
}

export interface SourceSnippet {
  id: string;
  documentId: string;
  filename: string;
  chunkIndex: number;
  score: number;
  content: string;
}

export type AskReason =
  | 'answered'
  | 'empty_store'
  | 'no_relevant_chunks'
  | 'insufficient_context';

export interface AskResponse {
  answer: string;
  answered: boolean;
  reason: AskReason;
  model: string;
  retrieval: {
    topK: number;
    similarityThreshold: number;
    topScore: number | null;
  };
  sources: SourceSnippet[];
}
