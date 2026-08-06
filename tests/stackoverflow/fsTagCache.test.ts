import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { FsTagCache } from '../../src/plugins/stackoverflow/cache/fsTagCache.js';
import { StackConfigLoader } from '../../src/plugins/stackoverflow/config/stackConfigLoader.js';

describe('FsTagCache Subsystem', () => {
  const testCacheDir = '.cache/test_stackoverflow_cache';
  const configLoader = new StackConfigLoader();
  const config = configLoader.load({
    tags: ['reactjs'],
    cacheDir: testCacheDir,
  });

  const cache = new FsTagCache(config);

  beforeEach(async () => {
    await fs.rm(testCacheDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testCacheDir, { recursive: true, force: true });
  });

  it('should return null when checkpoint does not exist', async () => {
    const checkpoint = await cache.getCheckpoint('reactjs');
    expect(checkpoint).toBeNull();
  });

  it('should save and load a tag checkpoint correctly', async () => {
    const cp = {
      tag: 'reactjs',
      currentPage: 3,
      hasMore: true,
      collectedCount: 300,
      updatedAt: new Date().toISOString(),
    };

    await cache.saveCheckpoint(cp);

    const loaded = await cache.getCheckpoint('reactjs');
    expect(loaded).not.toBeNull();
    expect(loaded?.currentPage).toBe(3);
    expect(loaded?.collectedCount).toBe(300);
    expect(loaded?.hasMore).toBe(true);
  });

  it('should clear a tag checkpoint file correctly', async () => {
    const cp = {
      tag: 'typescript',
      currentPage: 5,
      hasMore: false,
      collectedCount: 500,
      updatedAt: new Date().toISOString(),
    };

    await cache.saveCheckpoint(cp);
    await cache.clearCheckpoint('typescript');

    const loaded = await cache.getCheckpoint('typescript');
    expect(loaded).toBeNull();
  });
});
