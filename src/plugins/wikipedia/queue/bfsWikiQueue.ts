import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiCrawlConfig } from '../config/wikiConfig.js';
import { QueueItem } from '../types/index.js';
import { IWikiQueue } from './queueInterface.js';

/**
 * BfsWikiQueue Subsystem:
 * Manages FIFO BFS queue ordering, enforces maxDepth bounds, tracks visited URLs,
 * and handles resumable queue checkpoints (.cache/wikipedia/{seed}_checkpoint.json).
 */
export class BfsWikiQueue implements IWikiQueue {
  private queue: QueueItem[] = [];
  private readonly visitedSet = new Set<string>();
  private readonly maxDepth: number;
  private readonly cacheDir: string;

  constructor(config: WikiCrawlConfig) {
    this.maxDepth = config.maxDepth;
    this.cacheDir = config.cacheDir;
  }

  /**
   * Enqueues an item into the BFS queue if it satisfies depth and visited constraints.
   */
  public enqueue(item: QueueItem): boolean {
    const normalizedUrl = item.url.toLowerCase();

    if (this.visitedSet.has(normalizedUrl)) {
      return false;
    }

    if (item.depth > this.maxDepth) {
      return false;
    }

    if (this.queue.some((q) => q.url.toLowerCase() === normalizedUrl)) {
      return false;
    }

    this.queue.push(item);
    return true;
  }

  public dequeue(): QueueItem | undefined {
    return this.queue.shift();
  }

  public size(): number {
    return this.queue.length;
  }

  public isEmpty(): boolean {
    return this.queue.length === 0;
  }

  public isVisited(url: string): boolean {
    return this.visitedSet.has(url.toLowerCase());
  }

  public markVisited(url: string): void {
    this.visitedSet.add(url.toLowerCase());
  }

  public getVisitedCount(): number {
    return this.visitedSet.size;
  }

  private getCheckpointFilePath(seedSlug: string): string {
    const sanitized = seedSlug.toLowerCase().replace(/[^a-z0-9]/g, '_');
    return path.join(this.cacheDir, `${sanitized}_checkpoint.json`);
  }

  /**
   * Saves current queue and visited state to disk.
   */
  public async saveCheckpoint(seedSlug: string): Promise<void> {
    const filePath = this.getCheckpointFilePath(seedSlug);
    const data = {
      seedSlug,
      queue: this.queue,
      visited: Array.from(this.visitedSet),
      updatedAt: new Date().toISOString(),
    };

    await fs.mkdir(this.cacheDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(data, null, 2), 'utf-8');
  }

  /**
   * Restores queue and visited state from disk if present.
   */
  public async loadCheckpoint(seedSlug: string): Promise<boolean> {
    const filePath = this.getCheckpointFilePath(seedSlug);

    try {
      const content = await fs.readFile(filePath, 'utf-8');
      const data = JSON.parse(content);

      if (Array.isArray(data.queue) && Array.isArray(data.visited)) {
        this.queue = data.queue;
        this.visitedSet.clear();
        for (const url of data.visited) {
          this.visitedSet.add(url.toLowerCase());
        }
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  /**
   * Removes queue checkpoint file upon crawl completion.
   */
  public async clearCheckpoint(seedSlug: string): Promise<void> {
    const filePath = this.getCheckpointFilePath(seedSlug);
    try {
      await fs.unlink(filePath);
    } catch {
      // Ignore if file doesn't exist
    }
  }
}
