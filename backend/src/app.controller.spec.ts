import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { ConfigService } from '@nestjs/config';
import { AppController } from './app.controller.js';
import { EnvironmentVariables, validateEnv } from './config/env.validation.js';

describe('AppController', () => {
  it('returns health info without leaking GEMINI_API_KEY', () => {
    const validated = validateEnv({
      GEMINI_API_KEY: 'AIza-secret-should-not-appear',
      GEMINI_MODEL: 'gemini-3.5-flash-lite',
    });
    const configService = new ConfigService<EnvironmentVariables, true>(
      validated,
    );
    const controller = new AppController(configService);

    const result = controller.getHealth();
    const serialized = JSON.stringify(result);

    assert.equal(result.status, 'ok');
    assert.equal(result.geminiConfigured, true);
    assert.equal(result.models.llm, 'gemini-3.5-flash-lite');
    assert.equal(serialized.includes('AIza-secret-should-not-appear'), false);
  });
});
