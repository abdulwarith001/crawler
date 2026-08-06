import fs from 'node:fs/promises';
import path from 'node:path';
import { IDocQueue } from './queueInterface.js';
import { QueueItem } from '../types/index.js';
import { DocCrawlConfig } from '../config/docConfig.js';

export interface CheckpointData {
  domain: string;
  queue: QueueItem[];
  visited: string[];
  savedAt: string;
}

/**
 * BfsQueue Responsibility:
 * First-In-First-Out (FIFO) queue maintaining visited URL sets, crawl depth enforcement,
 * and persistent disk checkpointing for crash-recovery/resumable documentation crawling.
 */
export class BfsQueue implements IDocQueue {
  private queue: QueueItem[] = [];
  private visitedSet: Set<string> = new Set();
  private readonly cacheDir: string;
  private readonly maxDepth: number;

  constructor(config: DocCrawlConfig) {
    this.cacheDir = config.cacheDir;
    this.maxDepth = config.maxDepth;
  }

  public enqueue(item: QueueItem): boolean {
    const normalizedUrl = item.url.toLowerCase();

    if (this.visitedSet.has(normalizedUrl)) {
      return false;
    }

    if (item.depth > this.maxDepth) {
      return false;
    }

    // Check if already in unvisited queue
    if (this.queue.some((q) => q.url.toLowerCase() === normalizedUrl)) {
      return false;
    }

    this.queue.push(item);
    return true;
  }

  public dequeue(): QueueItem | undefined {
    return this.queue.shift();
  }

  public markVisited(url: string): void {
    this.visitedSet.add(url.toLowerCase());
  }

  public isVisited(url: string): boolean {
    return this.visitedSet.has(url.toLowerCase());
  }

  public size(): number {
    return this.queue.length;
  }

  public visitedCount(): number {
    return this.visitedSet.size;
  }

  public async saveCheckpoint(domain: string): Promise<void> {
    try {
      const safeDomain = domain.replace(/[/\\?%*:|"<>]/g, '_');
      const checkpointFile = path.join(this.cacheDir, `${safeDomain}_checkpoint.json`);

      await fs.mkdir(this.cacheDir, { recursive: true });

      const data: CheckpointData = {
        domain,
        queue: this.queue,
        visited: Array.from(this.visitedSet),
        savedAt: new Date().toISOString(),
      };

      await fs.writeFile(checkpointFile, JSON.stringify(data, null, 2), 'utf-8');
    } catch (err) {
      console.warn(`[BfsQueue Warning] Failed to save queue checkpoint for domain "${domain}":`, err);
    }
  }

  public async loadCheckpoint(domain: string): Promise<boolean> {
    try {
      const safeDomain = domain.replace(/[/\\?%*:|"<>]/g, '_');
      const checkpointFile = path.join(this.cacheDir, `${safeDomain}_checkpoint.json`);

      const content = await fs.readFile(checkpointFile, 'utf-8');
      const data = JSON.parse(content) as CheckpointData;

      if (data && Array.isArray(data.queue) && Array.isArray(data.visited)) {
        this.queue = data.queue;
        this.visitedSet = new Set(data.visited.map((v) => v.toLowerCase()));
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  public async clearCheckpoint(domain: string): Promise<void> {
    try {
      const safeDomain = domain.replace(/[/\\?%*:|"<>]/g, '_');
      const checkpointFile = path.join(this.cacheDir, `${safeDomain}_checkpoint.json`);
      await fs.unlink(checkpointFile);
    } catch {
      // Ignore missing file errors
    }
  }
}
