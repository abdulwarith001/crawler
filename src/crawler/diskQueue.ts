import * as fs from 'node:fs';
import * as path from 'node:path';
import { QueueItem } from '../types/index.js';
import { IQueue } from './queue.js';

export interface DiskQueueOptions {
  queueFilePath?: string;
  readBufferSize?: number;
  writeBufferSize?: number;
}

/**
 * DiskQueue provides a disk-backed FIFO queue implementing IQueue.
 *
 * Responsibilities:
 * - Persist pending crawl URLs line-by-line (.jsonl) to disk.
 * - Keep RAM footprint constant (< 5 MB) even when millions of URLs are queued.
 * - Maintain 100% synchronous compatibility with IQueue interface.
 */
export class DiskQueue implements IQueue {
  private filePath: string;
  private readBufferSize: number;
  private writeBufferSize: number;

  private totalEnqueued = 0;
  private totalDequeued = 0;

  private writeBuffer: QueueItem[] = [];
  private readBuffer: QueueItem[] = [];

  private readFd: number | null = null;
  private fileReadOffset = 0;
  private partialLineRemainder = '';

  constructor(options: DiskQueueOptions = {}) {
    const timestamp = Date.now();
    const defaultDir = path.join(process.cwd(), 'output', '.crawler_state');
    this.filePath = options.queueFilePath ?? path.join(defaultDir, `queue_${timestamp}.jsonl`);
    this.readBufferSize = options.readBufferSize ?? 500;
    this.writeBufferSize = options.writeBufferSize ?? 100;

    // Ensure directory exists
    const dir = path.dirname(this.filePath);
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }

    // Initialize or truncate file
    fs.writeFileSync(this.filePath, '', 'utf-8');
  }

  enqueue(item: QueueItem): void {
    this.writeBuffer.push(item);
    this.totalEnqueued++;

    if (this.writeBuffer.length >= this.writeBufferSize) {
      this.flushWriteBuffer();
    }
  }

  dequeue(): QueueItem | undefined {
    if (this.isEmpty()) {
      return undefined;
    }

    // If readBuffer is empty, try to replenish it from writeBuffer or disk
    if (this.readBuffer.length === 0) {
      this.replenishReadBuffer();
    }

    if (this.readBuffer.length > 0) {
      this.totalDequeued++;
      return this.readBuffer.shift();
    }

    return undefined;
  }

  peek(): QueueItem | undefined {
    if (this.isEmpty()) {
      return undefined;
    }

    if (this.readBuffer.length === 0) {
      this.replenishReadBuffer();
    }

    return this.readBuffer[0];
  }

  size(): number {
    return this.totalEnqueued - this.totalDequeued;
  }

  isEmpty(): boolean {
    return this.size() <= 0;
  }

  clear(): void {
    this.closeReadFd();
    this.writeBuffer = [];
    this.readBuffer = [];
    this.totalEnqueued = 0;
    this.totalDequeued = 0;
    this.fileReadOffset = 0;
    this.partialLineRemainder = '';

    if (fs.existsSync(this.filePath)) {
      try {
        fs.writeFileSync(this.filePath, '', 'utf-8');
      } catch {
        // ignore error during clear
      }
    }
  }

  /**
   * Cleans up file handles and deletes temporary queue files.
   */
  destroy(): void {
    this.clear();
    if (fs.existsSync(this.filePath)) {
      try {
        fs.unlinkSync(this.filePath);
      } catch {
        // ignore
      }
    }
  }

  private flushWriteBuffer(): void {
    if (this.writeBuffer.length === 0) return;

    const lines = this.writeBuffer.map((item) => JSON.stringify(item)).join('\n') + '\n';
    fs.appendFileSync(this.filePath, lines, 'utf-8');
    this.writeBuffer = [];
  }

  private replenishReadBuffer(): void {
    // If readBuffer is empty, but there are pending items in writeBuffer and disk is empty/read:
    // If writeBuffer contains all remaining items, transfer directly to readBuffer
    const itemsOnDiskCount = this.totalEnqueued - this.writeBuffer.length - (this.totalDequeued + this.readBuffer.length);

    if (itemsOnDiskCount <= 0 && this.writeBuffer.length > 0) {
      this.readBuffer = [...this.writeBuffer];
      this.writeBuffer = [];
      return;
    }

    // Flush any pending writes before reading from disk to ensure consistency
    this.flushWriteBuffer();

    // Read from disk file at fileReadOffset
    if (!fs.existsSync(this.filePath)) return;

    if (this.readFd === null) {
      this.readFd = fs.openSync(this.filePath, 'r');
    }

    const chunkSize = 64 * 1024; // 64 KB chunk
    const buffer = Buffer.alloc(chunkSize);

    while (this.readBuffer.length < this.readBufferSize) {
      const bytesRead = fs.readSync(this.readFd, buffer, 0, chunkSize, this.fileReadOffset);
      if (bytesRead === 0) {
        break; // EOF
      }

      this.fileReadOffset += bytesRead;
      const text = this.partialLineRemainder + buffer.toString('utf-8', 0, bytesRead);
      const lines = text.split('\n');

      // The last element may be an incomplete line
      this.partialLineRemainder = lines.pop() ?? '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed) {
          try {
            const item = JSON.parse(trimmed) as QueueItem;
            this.readBuffer.push(item);
          } catch {
            // Ignore corrupted lines
          }
        }
      }
    }

    // Handle leftover full line if at EOF
    if (this.readBuffer.length === 0 && this.partialLineRemainder.trim()) {
      try {
        const item = JSON.parse(this.partialLineRemainder.trim()) as QueueItem;
        this.readBuffer.push(item);
        this.partialLineRemainder = '';
      } catch {
        // ignore
      }
    }
  }

  private closeReadFd(): void {
    if (this.readFd !== null) {
      try {
        fs.closeSync(this.readFd);
      } catch {
        // ignore
      }
      this.readFd = null;
    }
  }
}
