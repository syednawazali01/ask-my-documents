import {
  BadGatewayException,
  HttpException,
  HttpStatus,
  Injectable,
  InternalServerErrorException,
  Logger,
  ServiceUnavailableException,
} from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { GoogleGenAI } from '@google/genai';
import {
  EnvironmentVariables,
  isGeminiKeyConfigured,
} from '../config/env.validation.js';

export interface GeminiModelsClient {
  embedContent(params: {
    model: string;
    contents: string | string[];
    config?: {
      outputDimensionality?: number;
      taskType?: string;
    };
  }): Promise<{ embeddings?: Array<{ values?: number[] }> }>;
  generateContent(params: {
    model: string;
    contents: string;
    config?: {
      systemInstruction?: string;
      temperature?: number;
    };
  }): Promise<{ text?: string }>;
}

/** Backwards-compatible alias kept for embedding tests. */
export type EmbeddingClient = Pick<GeminiModelsClient, 'embedContent'>;

export interface RetryOptions {
  maxRetries: number;
  baseDelayMs: number;
  sleep?: (ms: number) => Promise<void>;
  onRetry?: (attempt: number, maxRetries: number, delayMs: number) => void;
}

const DEFAULT_BATCH_SIZE = 16;
const DEFAULT_MAX_RETRIES = 3;
const DEFAULT_BASE_DELAY_MS = 1500;

/**
 * Checks whether an error thrown by the Gemini SDK represents a 429 rate limit.
 * Intentionally inspects only safe fields and never reads request headers or API keys.
 */
export function isRateLimitError(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false;
  }
  const candidate = error as { status?: unknown; message?: unknown };
  if (candidate.status === 429) {
    return true;
  }
  if (typeof candidate.message === 'string') {
    return (
      candidate.message.includes('429') ||
      candidate.message.includes('RESOURCE_EXHAUSTED')
    );
  }
  return false;
}

/**
 * Validates that every input text received exactly one finite embedding vector
 * with the configured dimensionality.
 */
export function validateEmbeddings(
  embeddings: Array<{ values?: number[] }> | undefined,
  expectedCount: number,
  expectedDimensions: number,
): number[][] {
  if (!Array.isArray(embeddings) || embeddings.length !== expectedCount) {
    const received = Array.isArray(embeddings) ? embeddings.length : 0;
    throw new InternalServerErrorException(
      `Embedding count mismatch: expected ${expectedCount}, received ${received}.`,
    );
  }

  return embeddings.map((item, idx) => {
    const values = item?.values;
    if (!Array.isArray(values) || values.length !== expectedDimensions) {
      const gotDim = Array.isArray(values) ? values.length : 0;
      throw new InternalServerErrorException(
        `Embedding dimension mismatch at index ${idx}: expected ${expectedDimensions}, received ${gotDim}.`,
      );
    }
    for (const num of values) {
      if (typeof num !== 'number' || !Number.isFinite(num)) {
        throw new InternalServerErrorException(
          `Invalid non-finite number in embedding vector at index ${idx}.`,
        );
      }
    }
    return values;
  });
}

/**
 * Runs an async operation and retries only on HTTP 429 rate-limit errors
 * using exponential backoff up to maxRetries.
 */
export async function retryOnRateLimit<T>(
  operation: () => Promise<T>,
  options: RetryOptions,
): Promise<T> {
  const sleep =
    options.sleep ??
    ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));

  let attempt = 0;
  while (true) {
    try {
      return await operation();
    } catch (error) {
      if (!isRateLimitError(error)) {
        throw error;
      }
      if (attempt >= options.maxRetries) {
        throw new HttpException(
          `Gemini API rate limit (429) persisted after ${options.maxRetries} retries. Please wait and try again.`,
          HttpStatus.TOO_MANY_REQUESTS,
        );
      }
      const delayMs = options.baseDelayMs * Math.pow(2, attempt);
      attempt += 1;
      options.onRetry?.(attempt, options.maxRetries, delayMs);
      await sleep(delayMs);
    }
  }
}

@Injectable()
export class GeminiService {
  private readonly logger = new Logger(GeminiService.name);
  private client: GoogleGenAI | null = null;

  constructor(
    private readonly configService: ConfigService<EnvironmentVariables, true>,
  ) {}

  getLlmModel(): string {
    return this.configService.get('GEMINI_MODEL', { infer: true });
  }

  getEmbeddingModel(): string {
    return this.configService.get('GEMINI_EMBEDDING_MODEL', { infer: true });
  }

  getEmbeddingDimensions(): number {
    return this.configService.get('GEMINI_EMBEDDING_DIMENSIONS', {
      infer: true,
    });
  }

  protected getModelsClient(): GeminiModelsClient {
    const apiKey = this.configService.get('GEMINI_API_KEY', { infer: true });
    if (!isGeminiKeyConfigured(apiKey)) {
      throw new ServiceUnavailableException(
        'GEMINI_API_KEY is not configured. Copy backend/.env.example to backend/.env and add your key.',
      );
    }
    if (!this.client) {
      this.client = new GoogleGenAI({ apiKey });
    }
    return this.client.models;
  }

  /**
   * Embeds document chunks and guarantees one validated vector per chunk.
   * Uses batches for gemini-embedding-001 (text-only, supports taskType),
   * and single requests for gemini-embedding-2 (which aggregates multi-item calls).
   */
  async embedDocuments(
    texts: string[],
    overrides?: {
      client?: EmbeddingClient;
      batchSize?: number;
      maxRetries?: number;
      baseDelayMs?: number;
      sleep?: (ms: number) => Promise<void>;
    },
  ): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }

    const model = this.getEmbeddingModel();
    const expectedDimensions = this.getEmbeddingDimensions();
    const modelsClient = overrides?.client ?? this.getModelsClient();
    const isEmbeddingV2 = model.startsWith('gemini-embedding-2');
    const batchSize = isEmbeddingV2
      ? 1
      : (overrides?.batchSize ?? DEFAULT_BATCH_SIZE);

    const retryOpts: RetryOptions = {
      maxRetries: overrides?.maxRetries ?? DEFAULT_MAX_RETRIES,
      baseDelayMs: overrides?.baseDelayMs ?? DEFAULT_BASE_DELAY_MS,
      sleep: overrides?.sleep,
      onRetry: (attempt, max, delay) => {
        this.logger.warn(
          `Gemini rate limit (429); retry ${attempt}/${max} in ${delay}ms.`,
        );
      },
    };

    const allVectors: number[][] = [];

    for (let i = 0; i < texts.length; i += batchSize) {
      const batch = texts.slice(i, i + batchSize);
      let response: { embeddings?: Array<{ values?: number[] }> };

      try {
        response = await retryOnRateLimit(
          () =>
            modelsClient.embedContent({
              model,
              contents: batch.length === 1 ? batch[0] : batch,
              config: {
                outputDimensionality: expectedDimensions,
                ...(isEmbeddingV2 ? {} : { taskType: 'RETRIEVAL_DOCUMENT' }),
              },
            }),
          retryOpts,
        );
      } catch (error) {
        if (error instanceof HttpException) {
          throw error;
        }
        const status =
          error && typeof error === 'object' && 'status' in error
            ? String((error as { status: unknown }).status)
            : 'unknown';
        this.logger.error(
          `Gemini embedding request failed (model=${model}, status=${status}).`,
        );
        throw new BadGatewayException(
          `Gemini embedding request failed (status=${status}). Check your GEMINI_API_KEY and GEMINI_EMBEDDING_MODEL in backend/.env.`,
        );
      }

      const vectors = validateEmbeddings(
        response.embeddings,
        batch.length,
        expectedDimensions,
      );
      allVectors.push(...vectors);
    }

    if (allVectors.length !== texts.length) {
      throw new InternalServerErrorException(
        `Embedding count mismatch: expected ${texts.length}, received ${allVectors.length}.`,
      );
    }

    return allVectors;
  }

  /**
   * Embeds a single user question using RETRIEVAL_QUERY for gemini-embedding-001.
   */
  async embedQuery(
    question: string,
    overrides?: {
      client?: EmbeddingClient;
      maxRetries?: number;
      baseDelayMs?: number;
      sleep?: (ms: number) => Promise<void>;
    },
  ): Promise<number[]> {
    const model = this.getEmbeddingModel();
    const expectedDimensions = this.getEmbeddingDimensions();
    const modelsClient = overrides?.client ?? this.getModelsClient();
    const isEmbeddingV2 = model.startsWith('gemini-embedding-2');

    const retryOpts: RetryOptions = {
      maxRetries: overrides?.maxRetries ?? DEFAULT_MAX_RETRIES,
      baseDelayMs: overrides?.baseDelayMs ?? DEFAULT_BASE_DELAY_MS,
      sleep: overrides?.sleep,
      onRetry: (attempt, max, delay) => {
        this.logger.warn(
          `Gemini query embedding rate limit (429); retry ${attempt}/${max} in ${delay}ms.`,
        );
      },
    };

    let response: { embeddings?: Array<{ values?: number[] }> };
    try {
      response = await retryOnRateLimit(
        () =>
          modelsClient.embedContent({
            model,
            contents: question,
            config: {
              outputDimensionality: expectedDimensions,
              ...(isEmbeddingV2 ? {} : { taskType: 'RETRIEVAL_QUERY' }),
            },
          }),
        retryOpts,
      );
    } catch (error) {
      if (error instanceof HttpException) {
        throw error;
      }
      const status =
        error && typeof error === 'object' && 'status' in error
          ? String((error as { status: unknown }).status)
          : 'unknown';
      this.logger.error(
        `Gemini query embedding failed (model=${model}, status=${status}).`,
      );
      throw new BadGatewayException(
        `Gemini query embedding failed (status=${status}). Check your GEMINI_API_KEY and GEMINI_EMBEDDING_MODEL in backend/.env.`,
      );
    }

    const [vector] = validateEmbeddings(
      response.embeddings,
      1,
      expectedDimensions,
    );
    return vector;
  }

  /**
   * Calls the configured Gemini LLM with a strict system instruction and low temperature.
   * Retries HTTP 429 rate-limit errors with exponential backoff.
   */
  async generateAnswer(
    params: {
      systemInstruction: string;
      prompt: string;
      temperature?: number;
    },
    overrides?: {
      client?: Pick<GeminiModelsClient, 'generateContent'>;
      maxRetries?: number;
      baseDelayMs?: number;
      sleep?: (ms: number) => Promise<void>;
    },
  ): Promise<string> {
    const model = this.getLlmModel();
    const modelsClient = overrides?.client ?? this.getModelsClient();

    const retryOpts: RetryOptions = {
      maxRetries: overrides?.maxRetries ?? DEFAULT_MAX_RETRIES,
      baseDelayMs: overrides?.baseDelayMs ?? DEFAULT_BASE_DELAY_MS,
      sleep: overrides?.sleep,
      onRetry: (attempt, max, delay) => {
        this.logger.warn(
          `Gemini generation rate limit (429); retry ${attempt}/${max} in ${delay}ms.`,
        );
      },
    };

    let response: { text?: string };
    try {
      response = await retryOnRateLimit(
        () =>
          modelsClient.generateContent({
            model,
            contents: params.prompt,
            config: {
              systemInstruction: params.systemInstruction,
              temperature: params.temperature ?? 0.1,
            },
          }),
        retryOpts,
      );
    } catch (error) {
      if (error instanceof HttpException) {
        throw error;
      }
      const status =
        error && typeof error === 'object' && 'status' in error
          ? String((error as { status: unknown }).status)
          : 'unknown';
      this.logger.error(
        `Gemini generation failed (model=${model}, status=${status}).`,
      );
      throw new BadGatewayException(
        `Gemini generation failed (status=${status}). Check your GEMINI_API_KEY and GEMINI_MODEL in backend/.env.`,
      );
    }

    const answer = response.text?.trim();
    if (!answer) {
      throw new BadGatewayException(
        'Gemini returned an empty answer. Please try again.',
      );
    }
    return answer;
  }
}
