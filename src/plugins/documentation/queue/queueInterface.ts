import { QueueItem } from '../types/index.js';

export interface IDocQueue {
  /**
   * Adds a new URL item to the FIFO queue if not already visited.
   */
  enqueue(item: QueueItem): boolean;

  /**
   * Dequeues the next URL item in BFS order.
   */
  dequeue(): QueueItem | undefined;

  /**
   * Marks a URL as visited.
   */
  markVisited(url: string): void;

  /**
   * Checks if a URL has already been visited.
   */
  isVisited(url: string): boolean;

  /**
   * Returns current count of queued items waiting to be processed.
   */
  size(): number;

  /**
   * Returns current count of visited URLs.
   */
  visitedCount(): number;

  /**
   * Saves queue state and visited set to disk checkpoint file.
   */
  saveCheckpoint(domain: string): Promise<void>;

  /**
   * Restores queue state and visited set from disk checkpoint file.
   * Returns true if checkpoint was successfully restored.
   */
  loadCheckpoint(domain: string): Promise<boolean>;

  /**
   * Clears checkpoint file from disk.
   */
  clearCheckpoint(domain: string): Promise<void>;
}
