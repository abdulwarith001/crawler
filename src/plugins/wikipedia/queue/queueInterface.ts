import { QueueItem } from '../types/index.js';

/**
 * Interface contract for Wikipedia BFS Queue & Checkpoint Subsystem.
 */
export interface IWikiQueue {
  enqueue(item: QueueItem): boolean;
  dequeue(): QueueItem | undefined;
  size(): number;
  isEmpty(): boolean;
  isVisited(url: string): boolean;
  markVisited(url: string): void;
  getVisitedCount(): number;
  saveCheckpoint(seedSlug: string): Promise<void>;
  loadCheckpoint(seedSlug: string): Promise<boolean>;
  clearCheckpoint(seedSlug: string): Promise<void>;
}
