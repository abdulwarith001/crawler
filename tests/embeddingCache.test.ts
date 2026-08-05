import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { EmbeddingCache } from '../src/cache/embeddingCache.js';

describe('EmbeddingCache', () => {
  const testCacheDir = path.join(process.cwd(), 'tests', 'cache_tmp');
  const testCacheFile = path.join(testCacheDir, '.test_embedding_cache.json');

  beforeEach(async () => {
    try {
      await fs.rm(testCacheDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  afterEach(async () => {
    try {
      await fs.rm(testCacheDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should compute deterministic SHA-256 hash for text', () => {
    const cache = new EmbeddingCache();
    const hash1 = cache.hashText('TypeScript Embeddings');
    const hash2 = cache.hashText('TypeScript Embeddings');
    const hash3 = cache.hashText('Different Text');

    expect(hash1).toBe(hash2);
    expect(hash1).not.toBe(hash3);
    expect(hash1.length).toBe(64); // SHA-256 hex length
  });

  it('should store and retrieve embedding vectors from cache map', () => {
    const cache = new EmbeddingCache();
    const text = 'Local vector caching test';
    const vector = [0.1, 0.2, 0.3];

    expect(cache.has(text)).toBe(false);
    expect(cache.get(text)).toBeNull();

    cache.set(text, vector);

    expect(cache.has(text)).toBe(true);
    expect(cache.get(text)).toEqual(vector);
  });

  it('should persist cache entries to disk and load them back', async () => {
    const cache1 = new EmbeddingCache({ cachePath: testCacheFile });
    await cache1.load();

    cache1.set('Text A', [0.1, 0.2]);
    cache1.set('Text B', [0.3, 0.4]);
    await cache1.save();

    // Verify file exists on disk
    const exists = await fs.access(testCacheFile).then(() => true).catch(() => false);
    expect(exists).toBe(true);

    // Initialize second cache instance from same file
    const cache2 = new EmbeddingCache({ cachePath: testCacheFile });
    await cache2.load();

    expect(cache2.size()).toBe(2);
    expect(cache2.get('Text A')).toEqual([0.1, 0.2]);
    expect(cache2.get('Text B')).toEqual([0.3, 0.4]);
  });
});
