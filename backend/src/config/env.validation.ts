import 'reflect-metadata';
import { plainToInstance, Type } from 'class-transformer';
import {
  IsInt,
  IsNotEmpty,
  IsNumber,
  IsOptional,
  IsString,
  Max,
  Min,
  validateSync,
} from 'class-validator';

/**
 * Defines and validates every environment variable used by the backend.
 * Failing fast at startup catches bad .env settings before any user hits an error.
 */
export class EnvironmentVariables {
  @Type(() => Number)
  @IsInt()
  @Min(1)
  @Max(65535)
  PORT: number = 3000;

  @IsString()
  @IsNotEmpty()
  FRONTEND_ORIGIN: string = 'http://localhost:5173';

  @IsOptional()
  @IsString()
  GEMINI_API_KEY: string = '';

  @IsString()
  @IsNotEmpty()
  GEMINI_MODEL: string = 'gemini-3.8-flash';

  @IsString()
  @IsNotEmpty()
  GEMINI_EMBEDDING_MODEL: string = 'gemini-embedding-001';

  @Type(() => Number)
  @IsInt()
  @Min(128)
  @Max(3072)
  GEMINI_EMBEDDING_DIMENSIONS: number = 768;

  @Type(() => Number)
  @IsInt()
  @Min(100)
  @Max(4000)
  CHUNK_SIZE: number = 800;

  @Type(() => Number)
  @IsInt()
  @Min(0)
  @Max(1000)
  CHUNK_OVERLAP: number = 150;

  @Type(() => Number)
  @IsInt()
  @Min(1)
  @Max(20)
  TOP_K: number = 4;

  @Type(() => Number)
  @IsNumber()
  @Min(0)
  @Max(1)
  SIMILARITY_THRESHOLD: number = 0.55;

  @Type(() => Number)
  @IsInt()
  @Min(1024)
  MAX_FILE_SIZE_BYTES: number = 10_485_760;
}

/**
 * Passed to ConfigModule.forRoot({ validate }).
 * Converts raw string env vars into typed values and throws a readable error if invalid.
 */
export function validateEnv(
  config: Record<string, unknown>,
): EnvironmentVariables {
  const validated = plainToInstance(EnvironmentVariables, config, {
    enableImplicitConversion: false,
  });

  const errors = validateSync(validated, {
    skipMissingProperties: false,
  });

  if (errors.length > 0) {
    const details = errors
      .map((err) => {
        const messages = err.constraints
          ? Object.values(err.constraints).join(', ')
          : 'invalid value';
        return `${err.property}: ${messages}`;
      })
      .join('; ');
    throw new Error(`Invalid environment configuration: ${details}`);
  }

  if (validated.CHUNK_OVERLAP >= validated.CHUNK_SIZE) {
    throw new Error(
      `Invalid environment configuration: CHUNK_OVERLAP (${validated.CHUNK_OVERLAP}) must be smaller than CHUNK_SIZE (${validated.CHUNK_SIZE})`,
    );
  }

  return validated;
}

/**
 * Returns true only when GEMINI_API_KEY is set to something other than the example placeholder.
 */
export function isGeminiKeyConfigured(apiKey: string | undefined): boolean {
  if (!apiKey) return false;
  const trimmed = apiKey.trim();
  return trimmed.length > 0 && trimmed !== 'your_gemini_api_key_here';
}
