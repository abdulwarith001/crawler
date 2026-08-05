import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as path from 'node:path';
import * as fs from 'node:fs';
import { DiskQueue } from '../src/crawler/diskQueue.js';
import { QueueItem } from '../src/types/index.js';

describe('DiskQueue', () => {
  let queue: DiskQueue;
  const testFilePath = path.join(process.cwd(), 'output', '.crawler_state', 'test_queue.jsonl');

  beforeEach(() => {
    queue = new DiskQueue({
      queueFilePath: testFilePath,
      readBufferSize: 10,
      writeBufferSize: 5,
    });
  });

  afterEach(() => {
    queue.destroy();
  });

  it('should initialize empty', () => {
    expect(queue.isEmpty()).toBe(true);
    expect(queue.size()).toBe(0);
    expect(queue.dequeue()).toBeUndefined();
    expect(queue.peek()).toBeUndefined();
  });

  it('should preserve FIFO order when enqueuing and dequeuing across buffer flushes', () => {
    const items: QueueItem[] = Array.from({ length: 25 }, (_, i) => ({
      url: `https://example.com/page/${i}`,
      depth: i,
      parent: i === 0 ? null : `https://example.com/page/${i - 1}`,
    }));

    for (const item of items) {
      queue.enqueue(item);
    }

    expect(queue.size()).toBe(25);
    expect(queue.isEmpty()).toBe(false);
    expect(queue.peek()).toEqual(items[0]);

    for (let i = 0; i < 25; i++) {
      expect(queue.size()).toBe(25 - i);
      const dequeued = queue.dequeue();
      expect(dequeued).toEqual(items[i]);
    }

    expect(queue.size()).toBe(0);
    expect(queue.isEmpty()).toBe(true);
    expect(queue.dequeue()).toBeUndefined();
  });

  it('should clear queue completely', () => {
    queue.enqueue({ url: 'https://example.com/1', depth: 0, parent: null });
    queue.enqueue({ url: 'https://example.com/2', depth: 0, parent: null });
    expect(queue.size()).toBe(2);

    queue.clear();
    expect(queue.size()).toBe(0);
    expect(queue.isEmpty()).toBe(true);
  });
});
