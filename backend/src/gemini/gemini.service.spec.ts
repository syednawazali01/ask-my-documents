import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { HttpException, HttpStatus } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { EnvironmentVariables, validateEnv } from '../config/env.validation.js';
import {
  EmbeddingClient,
  GeminiModelsClient,
  GeminiService,
  retryOnRateLimit,
  validateEmbeddings,
} from './gemini.service.js';

function makeService(overrides: Record<string, string> = {}) {
  const validated = validateEnv({
    GEMINI_EMBEDDING_MODEL: 'gemini-embedding-001',
    GEMINI_EMBEDDING_DIMENSIONS: '128',
    ...overrides,
  });
  return new GeminiService(
    new ConfigService<EnvironmentVariables, true>(validated),
  );
}

describe('retryOnRateLimit', () => {
  it('retries HTTP 429 errors with exponential backoff and succeeds', async () => {
    let calls = 0;
    const delays: number[] = [];

    const result = await retryOnRateLimit(
      async () => {
        calls += 1;
        if (calls < 3) {
          throw { status: 429, message: 'RESOURCE_EXHAUSTED' };
        }
        return 'ok';
      },
      {
        maxRetries: 3,
        baseDelayMs: 100,
        sleep: async (ms) => {
          delays.push(ms);
        },
      },
    );

    assert.equal(result, 'ok');
    assert.equal(calls, 3);
    assert.deepEqual(delays, [100, 200]);
  });

  it('stops after maxRetries and throws 429 HttpException', async () => {
    let calls = 0;
    const delays: number[] = [];

    await assert.rejects(
      () =>
        retryOnRateLimit(
          async () => {
            calls += 1;
            throw { status: 429, message: 'Too Many Requests' };
          },
          {
            maxRetries: 2,
            baseDelayMs: 50,
            sleep: async (ms) => {
              delays.push(ms);
            },
          },
        ),
      (err: unknown) =>
        err instanceof HttpException &&
        err.getStatus() === HttpStatus.TOO_MANY_REQUESTS,
    );

    assert.equal(calls, 3);
    assert.deepEqual(delays, [50, 100]);
  });

  it('does not retry non-429 errors', async () => {
    let calls = 0;

    await assert.rejects(
      () =>
        retryOnRateLimit(
          async () => {
            calls += 1;
            throw new Error('Bad API key');
          },
          {
            maxRetries: 3,
            baseDelayMs: 50,
            sleep: async () => undefined,
          },
        ),
      /Bad API key/,
    );

    assert.equal(calls, 1);
  });
});

describe('validateEmbeddings', () => {
  it('accepts exact count and dimension with finite numbers', () => {
    const vectors = validateEmbeddings(
      [{ values: [0.1, 0.2, 0.3, 0.4] }, { values: [-0.1, 0.0, 0.5, 1.0] }],
      2,
      4,
    );
    assert.equal(vectors.length, 2);
  });

  it('rejects missing embedding count', () => {
    assert.throws(
      () => validateEmbeddings([{ values: [0.1, 0.2, 0.3, 0.4] }], 2, 4),
      /count mismatch/i,
    );
  });

  it('rejects wrong embedding dimensionality', () => {
    assert.throws(
      () => validateEmbeddings([{ values: [0.1, 0.2] }], 1, 4),
      /dimension mismatch/i,
    );
  });

  it('rejects NaN or Infinity inside an embedding vector', () => {
    assert.throws(
      () => validateEmbeddings([{ values: [0.1, Number.NaN, 0.3, 0.4] }], 1, 4),
      /non-finite/i,
    );
  });
});

describe('GeminiService.embedDocuments (mocked client)', () => {
  it('batches gemini-embedding-001 with taskType RETRIEVAL_DOCUMENT', async () => {
    const service = makeService({
      GEMINI_EMBEDDING_MODEL: 'gemini-embedding-001',
      GEMINI_EMBEDDING_DIMENSIONS: '128',
    });
    const calls: Array<{ contents: string | string[]; taskType?: string }> = [];
    const vec = Array.from({ length: 128 }, (_, i) => i / 128);

    const mockClient: EmbeddingClient = {
      async embedContent(params) {
        calls.push({
          contents: params.contents,
          taskType: params.config?.taskType,
        });
        const items = Array.isArray(params.contents)
          ? params.contents
          : [params.contents];
        return { embeddings: items.map(() => ({ values: vec })) };
      },
    };

    const result = await service.embedDocuments(['c1', 'c2', 'c3'], {
      client: mockClient,
      batchSize: 2,
    });

    assert.equal(result.length, 3);
    assert.equal(calls.length, 2);
    assert.equal(calls[0].taskType, 'RETRIEVAL_DOCUMENT');
    assert.deepEqual(calls[0].contents, ['c1', 'c2']);
    assert.equal(calls[1].contents, 'c3');
  });

  it('sends one item at a time without taskType for gemini-embedding-2', async () => {
    const service = makeService({
      GEMINI_EMBEDDING_MODEL: 'gemini-embedding-2',
      GEMINI_EMBEDDING_DIMENSIONS: '128',
    });
    const calls: Array<{ contents: string | string[]; taskType?: string }> = [];
    const vec = Array.from({ length: 128 }, () => 0.25);

    const mockClient: EmbeddingClient = {
      async embedContent(params) {
        calls.push({
          contents: params.contents,
          taskType: params.config?.taskType,
        });
        return { embeddings: [{ values: vec }] };
      },
    };

    const result = await service.embedDocuments(['a', 'b'], {
      client: mockClient,
      batchSize: 16,
    });

    assert.equal(result.length, 2);
    assert.equal(calls.length, 2);
    assert.equal(calls[0].taskType, undefined);
    assert.equal(calls[0].contents, 'a');
  });
});

describe('GeminiService.embedQuery & generateAnswer (mocked client)', () => {
  it('uses RETRIEVAL_QUERY taskType for gemini-embedding-001', async () => {
    const service = makeService({
      GEMINI_EMBEDDING_MODEL: 'gemini-embedding-001',
      GEMINI_EMBEDDING_DIMENSIONS: '128',
    });
    let seenTaskType: string | undefined;
    const vec = Array.from({ length: 128 }, () => 0.1);

    const mockClient: EmbeddingClient = {
      async embedContent(params) {
        seenTaskType = params.config?.taskType;
        return { embeddings: [{ values: vec }] };
      },
    };

    const result = await service.embedQuery('When does it open?', {
      client: mockClient,
    });
    assert.equal(seenTaskType, 'RETRIEVAL_QUERY');
    assert.equal(result.length, 128);
  });

  it('retries 429 on generateAnswer and returns grounded text', async () => {
    const service = makeService({ GEMINI_MODEL: 'gemini-3.5-flash-lite' });
    let calls = 0;
    const mockClient: Pick<GeminiModelsClient, 'generateContent'> = {
      async generateContent() {
        calls += 1;
        if (calls === 1) {
          throw { status: 429, message: 'RESOURCE_EXHAUSTED' };
        }
        return { text: '  It opens at 8 AM.  ' };
      },
    };

    const answer = await service.generateAnswer(
      { systemInstruction: 'Only use sources.', prompt: 'When does it open?' },
      { client: mockClient, maxRetries: 2, baseDelayMs: 1, sleep: async () => undefined },
    );
    assert.equal(calls, 2);
    assert.equal(answer, 'It opens at 8 AM.');
  });

  it('rejects empty text from generateAnswer', async () => {
    const service = makeService();
    const mockClient: Pick<GeminiModelsClient, 'generateContent'> = {
      async generateContent() {
        return { text: '   ' };
      },
    };

    await assert.rejects(
      () =>
        service.generateAnswer(
          { systemInstruction: 'sys', prompt: 'q' },
          { client: mockClient },
        ),
      /empty answer/i,
    );
  });
});
