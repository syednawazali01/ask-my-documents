import { Controller, Get } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import {
  EnvironmentVariables,
  isGeminiKeyConfigured,
} from './config/env.validation.js';

@Controller('health')
export class AppController {
  constructor(
    private readonly configService: ConfigService<EnvironmentVariables, true>,
  ) {}

  /**
   * Non-secret health check endpoint to verify the server and .env configuration.
   */
  @Get()
  getHealth() {
    const apiKey = this.configService.get('GEMINI_API_KEY', { infer: true });

    return {
      status: 'ok',
      timestamp: new Date().toISOString(),
      geminiConfigured: isGeminiKeyConfigured(apiKey),
      models: {
        llm: this.configService.get('GEMINI_MODEL', { infer: true }),
        embedding: this.configService.get('GEMINI_EMBEDDING_MODEL', {
          infer: true,
        }),
        embeddingDimensions: this.configService.get(
          'GEMINI_EMBEDDING_DIMENSIONS',
          { infer: true },
        ),
      },
      chunkSettings: {
        chunkSize: this.configService.get('CHUNK_SIZE', { infer: true }),
        chunkOverlap: this.configService.get('CHUNK_OVERLAP', { infer: true }),
      },
      retrievalSettings: {
        topK: this.configService.get('TOP_K', { infer: true }),
        similarityThreshold: this.configService.get('SIMILARITY_THRESHOLD', {
          infer: true,
        }),
      },
    };
  }
}
