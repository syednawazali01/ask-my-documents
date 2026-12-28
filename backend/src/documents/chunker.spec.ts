import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { chunkText } from './chunker.js';

describe('chunkText', () => {
  it('returns an empty array for blank input', () => {
    assert.deepEqual(chunkText('   \n\r\n  ', { chunkSize: 100, chunkOverlap: 20 }), []);
  });

  it('returns a single chunk when text fits within chunkSize', () => {
    const chunks = chunkText('Hello world.\nThis is a short note.', {
      chunkSize: 100,
      chunkOverlap: 20,
    });
    assert.equal(chunks.length, 1);
    assert.equal(chunks[0].chunkIndex, 0);
    assert.equal(chunks[0].content, 'Hello world.\nThis is a short note.');
    assert.equal(chunks[0].startOffset, 0);
  });

  it('splits long text into overlapping chunks without losing text', () => {
    const paragraph =
      'NestJS organizes backend features into modules, controllers, and providers. ';
    const text = paragraph.repeat(8).trim();
    const chunks = chunkText(text, { chunkSize: 180, chunkOverlap: 40 });

    assert.ok(chunks.length > 2, 'Expected multiple chunks');
    for (let i = 0; i < chunks.length; i += 1) {
      assert.equal(chunks[i].chunkIndex, i);
      assert.ok(chunks[i].content.length <= 180);
      assert.ok(chunks[i].endOffset > chunks[i].startOffset);
    }

    // Subsequent chunks should start before the previous chunk ended (overlap).
    for (let i = 1; i < chunks.length; i += 1) {
      assert.ok(
        chunks[i].startOffset < chunks[i - 1].endOffset,
        'Expected overlapping offsets between consecutive chunks',
      );
    }
  });

  it('rejects invalid chunkSize or chunkOverlap', () => {
    assert.throws(() => chunkText('abc', { chunkSize: 0, chunkOverlap: 0 }));
    assert.throws(() => chunkText('abc', { chunkSize: 100, chunkOverlap: 100 }));
    assert.throws(() => chunkText('abc', { chunkSize: 100, chunkOverlap: -5 }));
  });
});
