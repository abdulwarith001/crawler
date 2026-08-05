import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { QueryCache } from '../src/cache/queryCache.js';

describe('QueryCache', () => {
  const cacheDir = path.join(process.cwd(), 'tests', 'query_cache_tmp');
  const cacheFile = path.join(cacheDir, '.query_cache.json');

  beforeEach(async () => {
    try {
      await fs.rm(cacheDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  afterEach(async () => {
    try {
      await fs.rm(cacheDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should store and retrieve cached query vector embeddings by query hash', async () => {
    const cache = new QueryCache({ cacheFilePath: cacheFile });
    await cache.load();

    const query = 'How do I use useEffect?';
    const embedding = [0.1, 0.2, 0.3];

    cache.set(query, embedding);
    await cache.save();

    const newCache = new QueryCache({ cacheFilePath: cacheFile });
    await newCache.load();

    const cachedVector = newCache.get('How do I use useEffect?');
    expect(cachedVector).toEqual(embedding);
  });
});
