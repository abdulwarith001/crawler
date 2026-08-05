import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';

export interface IVisitedStore {
  add(url: string): void;
  has(url: string): boolean;
  size(): number;
  clear(): void;
}

/**
 * InMemoryVisitedStore uses a standard JS Set<string>.
 * Suitable for small crawls and unit testing.
 */
export class InMemoryVisitedStore implements IVisitedStore {
  private visited = new Set<string>();

  add(url: string): void {
    this.visited.add(url);
  }

  has(url: string): boolean {
    return this.visited.has(url);
  }

  size(): number {
    return this.visited.size;
  }

  clear(): void {
    this.visited.clear();
  }
}

export interface HashedVisitedStoreOptions {
  logFilePath?: string;
  enableDiskLogging?: boolean;
}

/**
 * HashedVisitedStore uses 64-bit SHA-256 numeric hashes (BigInt) stored in memory.
 *
 * Responsibility:
 * - Reduces RAM consumption from ~200 bytes per URL down to 16 bytes per URL.
 * - 100,000 visited URLs consume < 2 MB RAM (vs > 50 MB for raw string Sets).
 * - Optionally logs visited URLs line-by-line to disk.
 */
export class HashedVisitedStore implements IVisitedStore {
  private hashSet = new Set<bigint>();
  private count = 0;
  private logFilePath: string | null = null;
  private logFd: number | null = null;

  constructor(options: HashedVisitedStoreOptions = {}) {
    if (options.enableDiskLogging) {
      const timestamp = Date.now();
      const defaultDir = path.join(process.cwd(), 'output', '.crawler_state');
      this.logFilePath = options.logFilePath ?? path.join(defaultDir, `visited_${timestamp}.txt`);

      const dir = path.dirname(this.logFilePath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      this.logFd = fs.openSync(this.logFilePath, 'a');
    }
  }

  static hashUrl(url: string): bigint {
    const hash = crypto.createHash('sha256').update(url).digest();
    return hash.readBigInt64BE(0);
  }

  add(url: string): void {
    const h = HashedVisitedStore.hashUrl(url);
    if (!this.hashSet.has(h)) {
      this.hashSet.add(h);
      this.count++;

      if (this.logFd !== null) {
        fs.writeSync(this.logFd, url + '\n');
      }
    }
  }

  has(url: string): boolean {
    const h = HashedVisitedStore.hashUrl(url);
    return this.hashSet.has(h);
  }

  size(): number {
    return this.count;
  }

  clear(): void {
    this.hashSet.clear();
    this.count = 0;
    if (this.logFd !== null) {
      fs.closeSync(this.logFd);
      if (this.logFilePath && fs.existsSync(this.logFilePath)) {
        try {
          fs.writeFileSync(this.logFilePath, '', 'utf-8');
          this.logFd = fs.openSync(this.logFilePath, 'a');
        } catch {
          // ignore
        }
      }
    }
  }

  destroy(): void {
    if (this.logFd !== null) {
      try {
        fs.closeSync(this.logFd);
      } catch {
        // ignore
      }
      this.logFd = null;
    }
    if (this.logFilePath && fs.existsSync(this.logFilePath)) {
      try {
        fs.unlinkSync(this.logFilePath);
      } catch {
        // ignore
      }
    }
    this.clear();
  }
}
