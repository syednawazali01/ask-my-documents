import { createHash, randomUUID } from 'node:crypto';
import path from 'node:path';
import {
  BadRequestException,
  ConflictException,
  Injectable,
} from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { EnvironmentVariables } from '../config/env.validation.js';
import { GeminiService } from '../gemini/gemini.service.js';
import { VectorStoreService } from '../vector-store/vector-store.service.js';
import {
  ChunkRecord,
  DocumentRecord,
} from '../vector-store/vector-store.types.js';
import { chunkText } from './chunker.js';
import { extractTextFromFile } from './text-extractor.js';

@Injectable()
export class DocumentsService {
  constructor(
    private readonly configService: ConfigService<EnvironmentVariables, true>,
    private readonly geminiService: GeminiService,
    private readonly vectorStore: VectorStoreService,
  ) {}

  async list() {
    return this.vectorStore.listDocuments();
  }

  async deleteById(id: string) {
    const deleted = await this.vectorStore.deleteDocument(id);
    return {
      deleted: true,
      document: deleted,
    };
  }

  async clearAll() {
    await this.vectorStore.clearAll();
    return {
      cleared: true,
      indexSettings: this.vectorStore.getCurrentIndexSettings(),
    };
  }

  /**
   * Ingestion pipeline:
   * 1. Validate file type/size and extract text.
   * 2. Fail fast if stored index settings do not match current .env settings.
   * 3. Reject duplicate content or filename BEFORE spending Gemini API calls.
   * 4. Split text into overlapping chunks.
   * 5. Embed ALL chunks and verify count + dimensionality.
   * 6. Save atomically ONLY after every chunk succeeded (never saves partial docs).
   */
  async uploadFile(file: Express.Multer.File | undefined) {
    if (!file) {
      throw new BadRequestException(
        'No file provided. Upload a .pdf or .txt file using the "file" field.',
      );
    }

    const maxBytes = this.configService.get('MAX_FILE_SIZE_BYTES', {
      infer: true,
    });
    if (file.size > maxBytes) {
      throw new BadRequestException(
        `File exceeds maximum allowed size of ${maxBytes} bytes.`,
      );
    }

    const safeFilename = path.basename(file.originalname).trim();
    if (!safeFilename) {
      throw new BadRequestException('Uploaded file must have a valid filename.');
    }

    const { text } = await extractTextFromFile(
      file.buffer,
      safeFilename,
      file.mimetype,
    );

    const store = await this.vectorStore.load();
    this.vectorStore.assertIndexCompatible(store);

    const contentHash = createHash('sha256').update(file.buffer).digest('hex');
    const duplicate = await this.vectorStore.findDuplicate(
      contentHash,
      safeFilename,
    );
    if (duplicate) {
      if (duplicate.contentHash === contentHash) {
        throw new ConflictException(
          `Duplicate content: this file has already been uploaded as "${duplicate.filename}".`,
        );
      }
      throw new ConflictException(
        `A document named "${duplicate.filename}" already exists. Delete it first or rename this file.`,
      );
    }

    const chunkSize = this.configService.get('CHUNK_SIZE', { infer: true });
    const chunkOverlap = this.configService.get('CHUNK_OVERLAP', {
      infer: true,
    });
    const textChunks = chunkText(text, { chunkSize, chunkOverlap });

    if (textChunks.length === 0) {
      throw new BadRequestException(
        'No text chunks could be created from this document.',
      );
    }

    const embeddings = await this.geminiService.embedDocuments(
      textChunks.map((chunk) => chunk.content),
    );

    const expectedDimensions = this.geminiService.getEmbeddingDimensions();
    if (embeddings.length !== textChunks.length) {
      throw new Error(
        `Embedding count mismatch: expected ${textChunks.length}, got ${embeddings.length}.`,
      );
    }

    const documentId = randomUUID();
    const document: DocumentRecord = {
      id: documentId,
      filename: safeFilename,
      mimeType: file.mimetype,
      sizeBytes: file.size,
      contentHash,
      chunkCount: textChunks.length,
      uploadedAt: new Date().toISOString(),
    };

    const chunkRecords: ChunkRecord[] = textChunks.map((chunk, index) => {
      const vector = embeddings[index];
      if (!vector || vector.length !== expectedDimensions) {
        throw new Error(
          `Embedding dimension mismatch for chunk ${index}: expected ${expectedDimensions}.`,
        );
      }
      return {
        id: `${documentId}:${chunk.chunkIndex}`,
        documentId,
        filename: safeFilename,
        chunkIndex: chunk.chunkIndex,
        content: chunk.content,
        startOffset: chunk.startOffset,
        endOffset: chunk.endOffset,
        embedding: vector,
      };
    });

    await this.vectorStore.addDocument(document, chunkRecords);

    return {
      document,
      indexSettings: this.vectorStore.getCurrentIndexSettings(),
    };
  }
}
