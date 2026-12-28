import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { isGeminiKeyConfigured, validateEnv } from './env.validation.js';

describe('validateEnv', () => {
  it('applies safe defaults when env vars are omitted', () => {
    const config = validateEnv({});
    assert.equal(config.PORT, 3000);
    assert.equal(config.FRONTEND_ORIGIN, 'http://localhost:5173');
    assert.equal(config.GEMINI_MODEL, 'gemini-3.8-flash');
    assert.equal(config.GEMINI_EMBEDDING_MODEL, 'gemini-embedding-001');
    assert.equal(config.GEMINI_EMBEDDING_DIMENSIONS, 768);
    assert.equal(config.CHUNK_SIZE, 800);
    assert.equal(config.CHUNK_OVERLAP, 150);
    assert.equal(config.TOP_K, 4);
    assert.equal(config.SIMILARITY_THRESHOLD, 0.55);
    assert.equal(config.MAX_FILE_SIZE_BYTES, 10_485_760);
  });

  it('parses valid string values into typed numbers', () => {
    const config = validateEnv({
      PORT: '4000',
      GEMINI_MODEL: 'gemini-3.5-flash-lite',
      CHUNK_SIZE: '500',
      CHUNK_OVERLAP: '100',
      TOP_K: '5',
      SIMILARITY_THRESHOLD: '0.62',
    });
    assert.equal(config.PORT, 4000);
    assert.equal(config.GEMINI_MODEL, 'gemini-3.5-flash-lite');
    assert.equal(config.CHUNK_SIZE, 500);
    assert.equal(config.CHUNK_OVERLAP, 100);
    assert.equal(config.TOP_K, 5);
    assert.equal(config.SIMILARITY_THRESHOLD, 0.62);
  });

  it('rejects CHUNK_OVERLAP >= CHUNK_SIZE', () => {
    assert.throws(
      () => validateEnv({ CHUNK_SIZE: '300', CHUNK_OVERLAP: '300' }),
      /CHUNK_OVERLAP/,
    );
  });

  it('rejects out-of-range SIMILARITY_THRESHOLD', () => {
    assert.throws(
      () => validateEnv({ SIMILARITY_THRESHOLD: '1.5' }),
      /SIMILARITY_THRESHOLD/,
    );
  });

  it('rejects invalid PORT values', () => {
    assert.throws(() => validateEnv({ PORT: '99999' }), /PORT/);
  });
});

describe('isGeminiKeyConfigured', () => {
  it('returns false for empty or placeholder values', () => {
    assert.equal(isGeminiKeyConfigured(undefined), false);
    assert.equal(isGeminiKeyConfigured(''), false);
    assert.equal(isGeminiKeyConfigured('   '), false);
    assert.equal(isGeminiKeyConfigured('your_gemini_api_key_here'), false);
  });

  it('returns true for a non-placeholder key', () => {
    assert.equal(isGeminiKeyConfigured('AIza-fake-test-key-value'), true);
  });
});
