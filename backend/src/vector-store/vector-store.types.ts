export interface IndexSettings {
  embeddingModel: string;
  embeddingDimensions: number;
  chunkSize: number;
  chunkOverlap: number;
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

export interface ChunkRecord {
  id: string;
  documentId: string;
  filename: string;
  chunkIndex: number;
  content: string;
  startOffset: number;
  endOffset: number;
  embedding: number[];
}

export interface VectorStoreFile {
  version: 1;
  indexSettings: IndexSettings;
  documents: DocumentRecord[];
  chunks: ChunkRecord[];
}

export interface SettingsMismatch {
  required: boolean;
  changes: string[];
  stored: IndexSettings;
  current: IndexSettings;
}
