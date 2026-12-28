import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { BadRequestException, ConflictException } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { EnvironmentVariables, validateEnv } from '../config/env.validation.js';
import { GeminiService } from '../gemini/gemini.service.js';
import { VectorStoreService } from '../vector-store/vector-store.service.js';
import { DocumentsService } from './documents.service.js';

function makeMinimalPdf(text: string): Buffer {
  const escaped = text.replace(/([()\\])/g, '\\$1');
  const contentStream = `BT /F1 12 Tf 72 720 Td (${escaped}) Tj ET`;
  const objects = [
    '1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj',
    '2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj',
    '3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj',
    `4 0 obj << /Length ${Buffer.byteLength(contentStream, 'utf8')} >> stream\n${contentStream}\nendstream endobj`,
    '5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj',
  ];

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(pdf, 'utf8'));
    pdf += `${obj}\n`;
  }
  const xrefOffset = Buffer.byteLength(pdf, 'utf8');
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i <= objects.length; i += 1) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer << /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  return Buffer.from(pdf, 'utf8');
}

function makeMulterFile(
  originalname: string,
  mimetype: string,
  content: Buffer,
): Express.Multer.File {
  return {
    fieldname: 'file',
    originalname,
    encoding: '7bit',
    mimetype,
    size: content.length,
    buffer: content,
    stream: undefined as never,
    destination: '',
    filename: '',
    path: '',
  };
}

describe('DocumentsService (mocked Gemini embeddings)', () => {
  let tmpDir: string;
  let storePath: string;
  let configService: ConfigService<EnvironmentVariables, true>;
  let vectorStore: VectorStoreService;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'askdocs-docs-'));
    storePath = path.join(tmpDir, 'vector-store.json');
    const validated = validateEnv({
      GEMINI_EMBEDDING_MODEL: 'gemini-embedding-001',
      GEMINI_EMBEDDING_DIMENSIONS: '128',
      CHUNK_SIZE: '120',
      CHUNK_OVERLAP: '20',
    });
    configService = new ConfigService<EnvironmentVariables, true>(validated);
    vectorStore = new VectorStoreService(configService);
    vectorStore.setStorePathForTests(storePath);
  });

  afterEach(async () => {
    await rm(tmpDir, { recursive: true, force: true });
  });

  it('uploads TXT and minimal PDF files and stores all chunks', async () => {
    const mockGemini = {
      getEmbeddingDimensions: () => 128,
      embedDocuments: async (texts: string[]) =>
        texts.map(() => Array.from({ length: 128 }, () => 0.1)),
    } as unknown as GeminiService;

    const service = new DocumentsService(
      configService,
      mockGemini,
      vectorStore,
    );

    const txtRes = await service.uploadFile(
      makeMulterFile(
        'guide.txt',
        'text/plain',
        Buffer.from('React and NestJS power the Ask My Documents web app. '.repeat(5)),
      ),
    );
    assert.ok(txtRes.document.chunkCount >= 2);

    const pdfRes = await service.uploadFile(
      makeMulterFile(
        'sample.pdf',
        'application/pdf',
        makeMinimalPdf('Hello from a real PDF parsed by pdf-parse v2!'),
      ),
    );
    assert.equal(pdfRes.document.chunkCount, 1);

    const listed = await service.list();
    assert.equal(listed.documents.length, 2);
    assert.equal(listed.totalChunks, txtRes.document.chunkCount + 1);
  });

  it('does NOT save a partly processed document when embedding fails', async () => {
    const failingGemini = {
      getEmbeddingDimensions: () => 128,
      embedDocuments: async () => {
        throw new Error('Simulated embedding API failure');
      },
    } as unknown as GeminiService;

    const service = new DocumentsService(
      configService,
      failingGemini,
      vectorStore,
    );

    await assert.rejects(
      () =>
        service.uploadFile(
          makeMulterFile(
            'broken.txt',
            'text/plain',
            Buffer.from('This document should never be saved partially.'.repeat(5)),
          ),
        ),
      /Simulated embedding API failure/,
    );

    const listed = await service.list();
    assert.equal(listed.documents.length, 0);
    assert.equal(listed.totalChunks, 0);
  });

  it('rejects duplicate uploads before calling Gemini', async () => {
    let embedCalls = 0;
    const mockGemini = {
      getEmbeddingDimensions: () => 128,
      embedDocuments: async (texts: string[]) => {
        embedCalls += 1;
        return texts.map(() => Array.from({ length: 128 }, () => 0.2));
      },
    } as unknown as GeminiService;

    const service = new DocumentsService(
      configService,
      mockGemini,
      vectorStore,
    );

    const fileContent = Buffer.from('Unique handbook content for deduplication test.');
    await service.uploadFile(
      makeMulterFile('handbook.txt', 'text/plain', fileContent),
    );
    assert.equal(embedCalls, 1);

    await assert.rejects(
      () =>
        service.uploadFile(
          makeMulterFile('handbook-copy.txt', 'text/plain', fileContent),
        ),
      ConflictException,
    );
    assert.equal(embedCalls, 1, 'Duplicate check should prevent calling Gemini');
  });

  it('rejects disguised non-PDF files and empty TXT files', async () => {
    const mockGemini = {
      getEmbeddingDimensions: () => 128,
      embedDocuments: async () => [],
    } as unknown as GeminiService;

    const service = new DocumentsService(
      configService,
      mockGemini,
      vectorStore,
    );

    await assert.rejects(
      () =>
        service.uploadFile(
          makeMulterFile(
            'fake.pdf',
            'application/pdf',
            Buffer.from('Not actually a PDF'),
          ),
        ),
      BadRequestException,
    );

    await assert.rejects(
      () =>
        service.uploadFile(
          makeMulterFile('empty.txt', 'text/plain', Buffer.from('   \n  ')),
        ),
      BadRequestException,
    );
  });
});
