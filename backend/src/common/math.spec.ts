import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { cosineSimilarity } from './math.js';

describe('cosineSimilarity', () => {
  it('returns 1 for identical direction vectors', () => {
    assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [2, 4, 6]) - 1) < 1e-12);
  });

  it('returns 0 for orthogonal vectors', () => {
    assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
  });

  it('returns -1 for opposite vectors', () => {
    assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) - -1) < 1e-12);
  });

  it('returns 0 for zero-length vectors instead of NaN', () => {
    assert.equal(cosineSimilarity([0, 0], [1, 2]), 0);
  });

  it('throws when vector lengths differ', () => {
    assert.throws(() => cosineSimilarity([1, 2], [1, 2, 3]), /mismatch/i);
  });
});
