import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { ConflictException, InternalServerErrorException } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { EnvironmentVariables, validateEnv } from '../config/env.validation.js';
import { VectorStoreService } from './vector-store.service.js';
import { ChunkRecord, DocumentRecord } from './vector-store.types.js';

function createStore(
  storePath: string,
  envOverrides: Record<string, string> = {},
) {
  const validated = validateEnv({
    GEMINI_EMBEDDING_MODEL: 'gemini-embedding-001',
    GEMINI_EMBEDDING_DIMENSIONS: '128',
    CHUNK_SIZE: '200',
    CHUNK_OVERLAP: '40',
    ...envOverrides,
  });
  const service = new VectorStoreService(
    new ConfigService<EnvironmentVariables, true>(validated),
  );
  service.setStorePathForTests(storePath);
  return service;
}

function makeDoc(id: string, filename: string, contentHash: string): DocumentRecord {
  return {
    id,
    filename,
    mimeType: 'text/plain',
    sizeBytes: 100,
    contentHash,
    chunkCount: 1,
    uploadedAt: '2026-12-28T12:00:00.000Z',
  };
}

function makeChunk(docId: string, filename: string, dim = 128): ChunkRecord {
  return {
    id: `${docId}:0`,
    documentId: docId,
    filename,
    chunkIndex: 0,
    content: 'Sample chunk content.',
    startOffset: 0,
    endOffset: 21,
    embedding: Array.from({ length: dim }, () => 0.5),
  };
}

describe('VectorStoreService', () => {
  let tmpDir: string;
  let storePath: string;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'askdocs-store-'));
    storePath = path.join(tmpDir, 'vector-store.json');
  });

  afterEach(async () => {
    await rm(tmpDir, { recursive: true, force: true });
  });

  it('saves indexSettings with documents and removes chunks on delete', async () => {
    const store = createStore(storePath);
    const doc = makeDoc('d1', 'notes.txt', 'hash1');
    await store.addDocument(doc, [makeChunk('d1', 'notes.txt')]);

    const listed = await store.listDocuments();
    assert.equal(listed.documents.length, 1);
    assert.equal(listed.totalChunks, 1);
    assert.equal(listed.settingsMismatch, null);
    assert.equal(listed.indexSettings.embeddingModel, 'gemini-embedding-001');
    assert.equal(listed.indexSettings.chunkSize, 200);

    await store.deleteDocument('d1');
    const afterDelete = await store.listDocuments();
    assert.equal(afterDelete.documents.length, 0);
    assert.equal(afterDelete.totalChunks, 0);
  });

  it('detects duplicate contentHash and duplicate filename', async () => {
    const store = createStore(storePath);
    await store.addDocument(
      makeDoc('d1', 'notes.txt', 'hash1'),
      [makeChunk('d1', 'notes.txt')],
    );

    await assert.rejects(
      () =>
        store.addDocument(
          makeDoc('d2', 'renamed.txt', 'hash1'),
          [makeChunk('d2', 'renamed.txt')],
        ),
      ConflictException,
    );

    await assert.rejects(
      () =>
        store.addDocument(
          makeDoc('d3', 'NOTES.TXT', 'hash2'),
          [makeChunk('d3', 'NOTES.TXT')],
        ),
      ConflictException,
    );
  });

  it('requires re-indexing when embedding model, dimensions, or chunk settings change', async () => {
    const storeV1 = createStore(storePath, { CHUNK_SIZE: '200' });
    await storeV1.addDocument(
      makeDoc('d1', 'notes.txt', 'hash1'),
      [makeChunk('d1', 'notes.txt')],
    );

    const storeV2 = createStore(storePath, {
      CHUNK_SIZE: '500',
      GEMINI_EMBEDDING_DIMENSIONS: '256',
    });
    const listed = await storeV2.listDocuments();
    assert.equal(listed.settingsMismatch?.required, true);
    assert.ok(listed.settingsMismatch?.changes.some((c) => c.includes('chunkSize')));
    assert.ok(
      listed.settingsMismatch?.changes.some((c) =>
        c.includes('embeddingDimensions'),
      ),
    );

    await assert.rejects(
      () =>
        storeV2.addDocument(
          makeDoc('d2', 'other.txt', 'hash2'),
          [makeChunk('d2', 'other.txt', 256)],
        ),
      ConflictException,
    );

    await storeV2.clearAll();
    const afterClear = await storeV2.listDocuments();
    assert.equal(afterClear.settingsMismatch, null);
    assert.equal(afterClear.indexSettings.chunkSize, 500);
    assert.equal(afterClear.indexSettings.embeddingDimensions, 256);
  });

  it('throws a clear error on corrupted JSON without overwriting the file', async () => {
    const corruptContent = '{ not valid json';
    await writeFile(storePath, corruptContent, 'utf8');
    const store = createStore(storePath);

    await assert.rejects(
      () => store.listDocuments(),
      (err: unknown) =>
        err instanceof InternalServerErrorException &&
        err.message.includes('corrupted'),
    );

    const stillThere = await readFile(storePath, 'utf8');
    assert.equal(stillThere, corruptContent);
  });

  it('throws a clear error when stored chunk embedding has wrong length', async () => {
    const store = createStore(storePath);
    await store.addDocument(
      makeDoc('d1', 'notes.txt', 'hash1'),
      [makeChunk('d1', 'notes.txt')],
    );

    const parsed = JSON.parse(await readFile(storePath, 'utf8'));
    parsed.chunks[0].embedding = [0.1, 0.2];
    await writeFile(storePath, JSON.stringify(parsed), 'utf8');

    await assert.rejects(
      () => store.listDocuments(),
      InternalServerErrorException,
    );
  });
});
