import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  ConflictException,
  Injectable,
  InternalServerErrorException,
  Logger,
  NotFoundException,
} from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { EnvironmentVariables } from '../config/env.validation.js';
import { cosineSimilarity } from '../common/math.js';
import {
  ChunkRecord,
  DocumentRecord,
  IndexSettings,
  SettingsMismatch,
  VectorStoreFile,
} from './vector-store.types.js';

const DEFAULT_STORE_PATH = path.resolve(
  process.cwd(),
  'data',
  'vector-store.json',
);

/**
 * Compares stored index settings against current configuration.
 * Returns human-readable descriptions of every difference.
 */
export function diffIndexSettings(
  stored: IndexSettings,
  current: IndexSettings,
): string[] {
  const changes: string[] = [];
  if (stored.embeddingModel !== current.embeddingModel) {
    changes.push(
      `embeddingModel: "${stored.embeddingModel}" -> "${current.embeddingModel}"`,
    );
  }
  if (stored.embeddingDimensions !== current.embeddingDimensions) {
    changes.push(
      `embeddingDimensions: ${stored.embeddingDimensions} -> ${current.embeddingDimensions}`,
    );
  }
  if (stored.chunkSize !== current.chunkSize) {
    changes.push(`chunkSize: ${stored.chunkSize} -> ${current.chunkSize}`);
  }
  if (stored.chunkOverlap !== current.chunkOverlap) {
    changes.push(
      `chunkOverlap: ${stored.chunkOverlap} -> ${current.chunkOverlap}`,
    );
  }
  return changes;
}

/**
 * Strictly validates the parsed JSON shape of vector-store.json.
 * Throws a clear error if the file was corrupted or manually edited incorrectly.
 */
export function parseAndValidateStore(
  rawJson: string,
  storePath: string,
): VectorStoreFile {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    throw new InternalServerErrorException(
      `Vector store file at "${storePath}" is corrupted (invalid JSON). Back it up and delete or restore it before continuing.`,
    );
  }

  if (!parsed || typeof parsed !== 'object') {
    throw new InternalServerErrorException(
      `Vector store file at "${storePath}" is corrupted (expected an object).`,
    );
  }

  const candidate = parsed as Partial<VectorStoreFile>;
  if (candidate.version !== 1) {
    throw new InternalServerErrorException(
      `Vector store file at "${storePath}" has unsupported version (${String(candidate.version)}).`,
    );
  }

  const settings = candidate.indexSettings;
  if (
    !settings ||
    typeof settings !== 'object' ||
    typeof settings.embeddingModel !== 'string' ||
    settings.embeddingModel.trim().length === 0 ||
    !Number.isInteger(settings.embeddingDimensions) ||
    settings.embeddingDimensions <= 0 ||
    !Number.isInteger(settings.chunkSize) ||
    settings.chunkSize <= 0 ||
    !Number.isInteger(settings.chunkOverlap) ||
    settings.chunkOverlap < 0 ||
    settings.chunkOverlap >= settings.chunkSize
  ) {
    throw new InternalServerErrorException(
      `Vector store file at "${storePath}" is corrupted (invalid indexSettings).`,
    );
  }

  if (!Array.isArray(candidate.documents) || !Array.isArray(candidate.chunks)) {
    throw new InternalServerErrorException(
      `Vector store file at "${storePath}" is corrupted (documents and chunks must be arrays).`,
    );
  }

  const docIds = new Set<string>();
  for (const doc of candidate.documents) {
    if (
      !doc ||
      typeof doc !== 'object' ||
      typeof doc.id !== 'string' ||
      typeof doc.filename !== 'string' ||
      typeof doc.contentHash !== 'string' ||
      !Number.isInteger(doc.chunkCount)
    ) {
      throw new InternalServerErrorException(
        `Vector store file at "${storePath}" is corrupted (invalid document entry).`,
      );
    }
    docIds.add(doc.id);
  }

  for (const chunk of candidate.chunks) {
    if (
      !chunk ||
      typeof chunk !== 'object' ||
      typeof chunk.id !== 'string' ||
      typeof chunk.documentId !== 'string' ||
      !docIds.has(chunk.documentId) ||
      typeof chunk.content !== 'string' ||
      !Array.isArray(chunk.embedding) ||
      chunk.embedding.length !== settings.embeddingDimensions ||
      chunk.embedding.some((n) => typeof n !== 'number' || !Number.isFinite(n))
    ) {
      throw new InternalServerErrorException(
        `Vector store file at "${storePath}" is corrupted (invalid chunk or embedding entry).`,
      );
    }
  }

  return candidate as VectorStoreFile;
}

@Injectable()
export class VectorStoreService {
  private readonly logger = new Logger(VectorStoreService.name);
  private writeQueue: Promise<void> = Promise.resolve();
  private storePathOverride?: string;

  constructor(
    private readonly configService: ConfigService<EnvironmentVariables, true>,
  ) {}

  setStorePathForTests(storePath: string): void {
    this.storePathOverride = storePath;
  }

  getStorePath(): string {
    return this.storePathOverride ?? DEFAULT_STORE_PATH;
  }

  getCurrentIndexSettings(): IndexSettings {
    return {
      embeddingModel: this.configService.get('GEMINI_EMBEDDING_MODEL', {
        infer: true,
      }),
      embeddingDimensions: this.configService.get(
        'GEMINI_EMBEDDING_DIMENSIONS',
        { infer: true },
      ),
      chunkSize: this.configService.get('CHUNK_SIZE', { infer: true }),
      chunkOverlap: this.configService.get('CHUNK_OVERLAP', { infer: true }),
    };
  }

  async load(): Promise<VectorStoreFile> {
    const storePath = this.getStorePath();
    if (!existsSync(storePath)) {
      return {
        version: 1,
        indexSettings: this.getCurrentIndexSettings(),
        documents: [],
        chunks: [],
      };
    }

    let raw: string;
    try {
      raw = await readFile(storePath, 'utf8');
    } catch {
      throw new InternalServerErrorException(
        `Unable to read vector store file at "${storePath}".`,
      );
    }

    return parseAndValidateStore(raw, storePath);
  }

  getSettingsMismatch(store: VectorStoreFile): SettingsMismatch | null {
    if (store.documents.length === 0) {
      return null;
    }
    const current = this.getCurrentIndexSettings();
    const changes = diffIndexSettings(store.indexSettings, current);
    if (changes.length === 0) {
      return null;
    }
    return {
      required: true,
      changes,
      stored: store.indexSettings,
      current,
    };
  }

  assertIndexCompatible(store: VectorStoreFile): void {
    const mismatch = this.getSettingsMismatch(store);
    if (mismatch) {
      throw new ConflictException(
        `Index settings changed (${mismatch.changes.join(', ')}). Re-indexing is required: clear all documents (DELETE /api/documents) and upload them again.`,
      );
    }
  }

  async listDocuments(): Promise<{
    indexSettings: IndexSettings;
    settingsMismatch: SettingsMismatch | null;
    totalChunks: number;
    documents: DocumentRecord[];
  }> {
    const store = await this.load();
    return {
      indexSettings: store.indexSettings,
      settingsMismatch: this.getSettingsMismatch(store),
      totalChunks: store.chunks.length,
      documents: store.documents,
    };
  }

  async findDuplicate(
    contentHash: string,
    filename: string,
  ): Promise<DocumentRecord | null> {
    const store = await this.load();
    const normalizedName = filename.toLowerCase();
    return (
      store.documents.find(
        (doc) =>
          doc.contentHash === contentHash ||
          doc.filename.toLowerCase() === normalizedName,
      ) ?? null
    );
  }

  /**
   * Saves a complete document and all of its chunks atomically.
   * Serializes concurrent writes so two uploads cannot overwrite each other.
   */
  async addDocument(
    document: DocumentRecord,
    chunks: ChunkRecord[],
  ): Promise<void> {
    await this.runExclusive(async () => {
      const store = await this.load();
      this.assertIndexCompatible(store);

      const currentSettings = this.getCurrentIndexSettings();
      if (store.documents.length === 0) {
        store.indexSettings = currentSettings;
      }

      if (chunks.length !== document.chunkCount || chunks.length === 0) {
        throw new InternalServerErrorException(
          'Refusing to save incomplete document chunks.',
        );
      }

      for (const chunk of chunks) {
        if (chunk.documentId !== document.id) {
          throw new InternalServerErrorException(
            'Chunk documentId mismatch while saving.',
          );
        }
        if (
          !Array.isArray(chunk.embedding) ||
          chunk.embedding.length !== currentSettings.embeddingDimensions ||
          chunk.embedding.some((n) => typeof n !== 'number' || !Number.isFinite(n))
        ) {
          throw new InternalServerErrorException(
            `Refusing to save chunk ${chunk.chunkIndex}: invalid embedding vector.`,
          );
        }
      }

      const duplicateByHash = store.documents.find(
        (doc) => doc.contentHash === document.contentHash,
      );
      if (duplicateByHash) {
        throw new ConflictException(
          `Duplicate content: this file has already been uploaded as "${duplicateByHash.filename}".`,
        );
      }

      const duplicateByName = store.documents.find(
        (doc) => doc.filename.toLowerCase() === document.filename.toLowerCase(),
      );
      if (duplicateByName) {
        throw new ConflictException(
          `A document named "${duplicateByName.filename}" already exists. Delete it first or rename this file.`,
        );
      }

      store.documents.push(document);
      store.chunks.push(...chunks);
      await this.saveAtomic(store);
    });
  }

  async deleteDocument(id: string): Promise<DocumentRecord> {
    let removed: DocumentRecord | undefined;

    await this.runExclusive(async () => {
      const store = await this.load();
      const idx = store.documents.findIndex((doc) => doc.id === id);
      if (idx === -1) {
        throw new NotFoundException(`Document with id "${id}" not found.`);
      }
      [removed] = store.documents.splice(idx, 1);
      store.chunks = store.chunks.filter((chunk) => chunk.documentId !== id);
      if (store.documents.length === 0) {
        store.indexSettings = this.getCurrentIndexSettings();
      }
      await this.saveAtomic(store);
    });

    return removed!;
  }

  /**
   * Clears all indexed documents and resets indexSettings to current .env values.
   */
  async clearAll(): Promise<void> {
    await this.runExclusive(async () => {
      const emptyStore: VectorStoreFile = {
        version: 1,
        indexSettings: this.getCurrentIndexSettings(),
        documents: [],
        chunks: [],
      };
      await this.saveAtomic(emptyStore);
    });
  }

  /**
   * Scores every stored chunk against the query vector using cosine similarity,
   * returning up to topK chunks that meet similarityThreshold plus the highest raw score.
   */
  searchSimilarChunks(
    store: VectorStoreFile,
    queryEmbedding: number[],
    topK: number,
    similarityThreshold: number,
  ): {
    topScore: number | null;
    matches: Array<{ chunk: ChunkRecord; score: number }>;
  } {
    if (store.chunks.length === 0) {
      return { topScore: null, matches: [] };
    }

    const scored = store.chunks
      .map((chunk) => ({
        chunk,
        score: cosineSimilarity(queryEmbedding, chunk.embedding),
      }))
      .sort((a, b) => b.score - a.score);

    const topScore = scored[0].score;
    const matches = scored
      .filter((item) => item.score >= similarityThreshold)
      .slice(0, topK);

    return { topScore, matches };
  }

  private async saveAtomic(store: VectorStoreFile): Promise<void> {
    const storePath = this.getStorePath();
    const dir = path.dirname(storePath);
    const tmpPath = `${storePath}.tmp`;

    await mkdir(dir, { recursive: true });
    try {
      await writeFile(tmpPath, JSON.stringify(store, null, 2), 'utf8');
      await rename(tmpPath, storePath);
    } catch (error) {
      await unlink(tmpPath).catch(() => undefined);
      this.logger.error(
        `Failed to write vector store atomically at "${storePath}".`,
        error instanceof Error ? error.stack : String(error),
      );
      throw new InternalServerErrorException(
        'Failed to save documents to the local vector store.',
      );
    }
  }

  private runExclusive<T>(task: () => Promise<T>): Promise<T> {
    const next = this.writeQueue.then(task, task);
    this.writeQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }
}
