import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { FsCommitCache } from '../../src/plugins/github/cache/fsCommitCache.js';
import { CollectorConfigLoader } from '../../src/plugins/github/config/configLoader.js';

describe('FsCommitCache', () => {
  const testCacheDir = path.join(process.cwd(), '.test-cache-github');
  const config = new CollectorConfigLoader().load({ cacheDir: testCacheDir });
  let cache: FsCommitCache;

  beforeEach(() => {
    cache = new FsCommitCache(config);
  });

  afterEach(async () => {
    await cache.clear();
    try {
      await fs.rm(testCacheDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should return true for new uncached repositories', async () => {
    const changed = await cache.hasChanged('facebook/react', 'sha_v1');
    expect(changed).toBe(true);
  });

  it('should store and retrieve commit SHAs', async () => {
    await cache.setCommitSha('facebook/react', 'sha_v1');
    const sha = await cache.getCommitSha('facebook/react');

    expect(sha).toBe('sha_v1');
  });

  it('should detect unchanged repositories (hasChanged === false)', async () => {
    await cache.setCommitSha('facebook/react', 'sha_v1');
    const changed = await cache.hasChanged('facebook/react', 'sha_v1');

    expect(changed).toBe(false);
  });

  it('should detect modified repositories (hasChanged === true)', async () => {
    await cache.setCommitSha('facebook/react', 'sha_v1');
    const changed = await cache.hasChanged('facebook/react', 'sha_v2_new');

    expect(changed).toBe(true);
  });

  it('should handle case-insensitive repository names', async () => {
    await cache.setCommitSha('FACEBOOK/REACT', 'sha_v1');
    const sha = await cache.getCommitSha('facebook/react');

    expect(sha).toBe('sha_v1');
  });
});
