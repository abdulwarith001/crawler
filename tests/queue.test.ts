import { describe, it, expect, beforeEach } from 'vitest';
import { InMemoryQueue } from '../src/crawler/queue.js';
import { QueueItem } from '../src/types/index.js';

describe('InMemoryQueue', () => {
  let queue: InMemoryQueue;

  beforeEach(() => {
    queue = new InMemoryQueue();
  });

  it('should initialize empty', () => {
    expect(queue.isEmpty()).toBe(true);
    expect(queue.size()).toBe(0);
    expect(queue.dequeue()).toBeUndefined();
    expect(queue.peek()).toBeUndefined();
  });

  it('should preserve FIFO order when enqueuing and dequeuing', () => {
    const item1: QueueItem = { url: 'https://example.com/1', depth: 0, parent: null };
    const item2: QueueItem = { url: 'https://example.com/2', depth: 1, parent: 'https://example.com/1' };

    queue.enqueue(item1);
    queue.enqueue(item2);

    expect(queue.size()).toBe(2);
    expect(queue.isEmpty()).toBe(false);
    expect(queue.peek()).toEqual(item1);

    expect(queue.dequeue()).toEqual(item1);
    expect(queue.size()).toBe(1);
    expect(queue.peek()).toEqual(item2);

    expect(queue.dequeue()).toEqual(item2);
    expect(queue.size()).toBe(0);
    expect(queue.isEmpty()).toBe(true);
  });

  it('should clear all items', () => {
    queue.enqueue({ url: 'https://example.com', depth: 0, parent: null });
    expect(queue.size()).toBe(1);
    queue.clear();
    expect(queue.size()).toBe(0);
    expect(queue.isEmpty()).toBe(true);
  });
});
