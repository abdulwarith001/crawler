import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as path from 'node:path';
import { InMemoryVisitedStore, HashedVisitedStore } from '../src/crawler/visitedStore.js';

describe('InMemoryVisitedStore', () => {
  let store: InMemoryVisitedStore;

  beforeEach(() => {
    store = new InMemoryVisitedStore();
  });

  it('should track visited URLs', () => {
    expect(store.size()).toBe(0);
    expect(store.has('https://example.com')).toBe(false);

    store.add('https://example.com');
    expect(store.size()).toBe(1);
    expect(store.has('https://example.com')).toBe(true);

    // Duplicate add should not increment size
    store.add('https://example.com');
    expect(store.size()).toBe(1);
  });

  it('should clear stored URLs', () => {
    store.add('https://example.com/1');
    store.add('https://example.com/2');
    expect(store.size()).toBe(2);

    store.clear();
    expect(store.size()).toBe(0);
    expect(store.has('https://example.com/1')).toBe(false);
  });
});

describe('HashedVisitedStore', () => {
  let store: HashedVisitedStore;
  const logPath = path.join(process.cwd(), 'output', '.crawler_state', 'test_visited.txt');

  beforeEach(() => {
    store = new HashedVisitedStore({
      logFilePath: logPath,
      enableDiskLogging: true,
    });
  });

  afterEach(() => {
    store.destroy();
  });

  it('should hash and deduplicate visited URLs in memory and disk log', () => {
    expect(store.size()).toBe(0);
    expect(store.has('https://example.com/page-1')).toBe(false);

    store.add('https://example.com/page-1');
    store.add('https://example.com/page-2');

    expect(store.size()).toBe(2);
    expect(store.has('https://example.com/page-1')).toBe(true);
    expect(store.has('https://example.com/page-2')).toBe(true);
    expect(store.has('https://example.com/page-3')).toBe(false);

    // Adding duplicate does not increment size
    store.add('https://example.com/page-1');
    expect(store.size()).toBe(2);
  });

  it('should generate consistent BigInt hashes for identical URLs', () => {
    const hash1 = HashedVisitedStore.hashUrl('https://dev.to/article/1');
    const hash2 = HashedVisitedStore.hashUrl('https://dev.to/article/1');
    const hash3 = HashedVisitedStore.hashUrl('https://dev.to/article/2');

    expect(hash1).toBe(hash2);
    expect(hash1).not.toBe(hash3);
  });
});
