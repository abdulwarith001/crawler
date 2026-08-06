import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { BfsQueue } from '../../src/plugins/documentation/queue/bfsQueue.js';
import { DocConfigLoader } from '../../src/plugins/documentation/config/docConfigLoader.js';

describe('BfsQueue', () => {
  const testCacheDir = path.join(process.cwd(), '.test-cache-documentation');
  const config = new DocConfigLoader().load({
    seedUrl: 'https://react.dev',
    cacheDir: testCacheDir,
    maxDepth: 2,
  });
  let queue: BfsQueue;

  beforeEach(() => {
    queue = new BfsQueue(config);
  });

  afterEach(async () => {
    await queue.clearCheckpoint('react.dev');
    try {
      await fs.rm(testCacheDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should enqueue and dequeue items in FIFO order', () => {
    queue.enqueue({ url: 'https://react.dev/learn', depth: 0, parentUrl: null });
    queue.enqueue({ url: 'https://react.dev/reference', depth: 1, parentUrl: 'https://react.dev/learn' });

    expect(queue.size()).toBe(2);

    const first = queue.dequeue();
    expect(first?.url).toBe('https://react.dev/learn');

    const second = queue.dequeue();
    expect(second?.url).toBe('https://react.dev/reference');

    expect(queue.size()).toBe(0);
  });

  it('should reject items exceeding maxDepth', () => {
    const added = queue.enqueue({ url: 'https://react.dev/too-deep', depth: 3, parentUrl: null });
    expect(added).toBe(false);
    expect(queue.size()).toBe(0);
  });

  it('should track visited URLs and reject duplicates', () => {
    queue.markVisited('https://react.dev/learn');
    expect(queue.isVisited('https://react.dev/learn')).toBe(true);

    const added = queue.enqueue({ url: 'https://react.dev/learn', depth: 1, parentUrl: null });
    expect(added).toBe(false);
  });

  it('should save and restore checkpoint state from disk', async () => {
    queue.enqueue({ url: 'https://react.dev/learn', depth: 1, parentUrl: null });
    queue.markVisited('https://react.dev/');

    await queue.saveCheckpoint('react.dev');

    const restoredQueue = new BfsQueue(config);
    const restored = await restoredQueue.loadCheckpoint('react.dev');

    expect(restored).toBe(true);
    expect(restoredQueue.size()).toBe(1);
    expect(restoredQueue.isVisited('https://react.dev/')).toBe(true);
    expect(restoredQueue.dequeue()?.url).toBe('https://react.dev/learn');
  });
});
