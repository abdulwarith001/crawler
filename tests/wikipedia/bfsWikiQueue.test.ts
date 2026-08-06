import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import { BfsWikiQueue } from '../../src/plugins/wikipedia/queue/bfsWikiQueue.js';
import { WikiConfigLoader } from '../../src/plugins/wikipedia/config/wikiConfigLoader.js';

describe('BfsWikiQueue Subsystem', () => {
  const testCacheDir = '.cache/test_wikipedia_queue';
  const configLoader = new WikiConfigLoader();
  const config = configLoader.load({
    seeds: ['Artificial intelligence'],
    maxDepth: 2,
    cacheDir: testCacheDir,
  });

  let queue: BfsWikiQueue;

  beforeEach(async () => {
    await fs.rm(testCacheDir, { recursive: true, force: true });
    queue = new BfsWikiQueue(config);
  });

  afterEach(async () => {
    await fs.rm(testCacheDir, { recursive: true, force: true });
  });

  it('should enqueue items within maxDepth and dequeue in FIFO order', () => {
    expect(
      queue.enqueue({
        url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
        depth: 0,
        parentUrl: null,
      })
    ).toBe(true);

    expect(
      queue.enqueue({
        url: 'https://en.wikipedia.org/wiki/Machine_learning',
        depth: 1,
        parentUrl: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      })
    ).toBe(true);

    expect(queue.size()).toBe(2);
    expect(queue.dequeue()?.url).toBe('https://en.wikipedia.org/wiki/Artificial_intelligence');
  });

  it('should reject items that exceed maxDepth or are already visited', () => {
    queue.markVisited('https://en.wikipedia.org/wiki/Artificial_intelligence');

    expect(
      queue.enqueue({
        url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
        depth: 0,
        parentUrl: null,
      })
    ).toBe(false);

    expect(
      queue.enqueue({
        url: 'https://en.wikipedia.org/wiki/Deep_learning',
        depth: 3, // maxDepth is 2
        parentUrl: null,
      })
    ).toBe(false);
  });

  it('should save and restore checkpoint state from disk', async () => {
    queue.enqueue({
      url: 'https://en.wikipedia.org/wiki/Machine_learning',
      depth: 1,
      parentUrl: null,
    });
    queue.markVisited('https://en.wikipedia.org/wiki/Artificial_intelligence');

    await queue.saveCheckpoint('ai');

    const newQueue = new BfsWikiQueue(config);
    const restored = await newQueue.loadCheckpoint('ai');

    expect(restored).toBe(true);
    expect(newQueue.size()).toBe(1);
    expect(newQueue.isVisited('https://en.wikipedia.org/wiki/Artificial_intelligence')).toBe(true);
  });
});
