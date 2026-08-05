import { QueueItem } from '../types/index.js';

/**
 * Reusable FIFO Queue interface for crawler task management.
 */
export interface IQueue {
  enqueue(item: QueueItem): void;
  dequeue(): QueueItem | undefined;
  peek(): QueueItem | undefined;
  size(): number;
  isEmpty(): boolean;
  clear(): void;
}

/**
 * InMemoryQueue provides a simple FIFO queue for BFS (Breadth-First Search) crawling.
 *
 * Responsibility:
 * - Maintain ordered sequence of pending URLs to visit.
 * - Simple FIFO semantics ensure depth-by-depth page exploration.
 */
export class InMemoryQueue implements IQueue {
  private items: QueueItem[] = [];

  enqueue(item: QueueItem): void {
    this.items.push(item);
  }

  dequeue(): QueueItem | undefined {
    return this.items.shift();
  }

  peek(): QueueItem | undefined {
    return this.items[0];
  }

  size(): number {
    return this.items.length;
  }

  isEmpty(): boolean {
    return this.items.length === 0;
  }

  clear(): void {
    this.items = [];
  }
}
