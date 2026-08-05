import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import * as crypto from 'node:crypto';

export interface CachedQueryEntry {
  query: string;
  embedding: number[];
  timestamp: number;
}

export interface QueryCacheConfig {
  cacheFilePath?: string;
}

/**
 * QueryCache responsibility:
 * Persists and reuses query vector embeddings using SHA-256 query hashing to eliminate redundant Ollama API calls.
 */
export class QueryCache {
  private cacheFilePath: string;
  private memoryCache: Map<string, CachedQueryEntry>;
  private isLoaded: boolean = false;

  constructor(config: QueryCacheConfig = {}) {
    this.cacheFilePath =
      config.cacheFilePath ?? path.join(process.cwd(), 'output', '.query_cache.json');
    this.memoryCache = new Map<string, CachedQueryEntry>();
  }

  private hashQuery(query: string): string {
    const normalized = query.trim().toLowerCase();
    return crypto.createHash('sha256').update(normalized).digest('hex');
  }

  async load(): Promise<void> {
    if (this.isLoaded) return;

    try {
      const data = await fs.readFile(this.cacheFilePath, 'utf-8');
      const entries: Record<string, CachedQueryEntry> = JSON.parse(data);

      this.memoryCache.clear();
      for (const [key, entry] of Object.entries(entries)) {
        if (entry && Array.isArray(entry.embedding)) {
          this.memoryCache.set(key, entry);
        }
      }
    } catch {
      // If cache file does not exist yet, start with empty map
      this.memoryCache.clear();
    }

    this.isLoaded = true;
  }

  async save(): Promise<void> {
    try {
      await fs.mkdir(path.dirname(this.cacheFilePath), { recursive: true });
      const obj: Record<string, CachedQueryEntry> = {};

      for (const [key, entry] of this.memoryCache.entries()) {
        obj[key] = entry;
      }

      await fs.writeFile(this.cacheFilePath, JSON.stringify(obj, null, 2), 'utf-8');
    } catch (err: any) {
      console.warn(`⚠️ Failed to save query cache to disk: ${err.message}`);
    }
  }

  get(query: string): number[] | undefined {
    const key = this.hashQuery(query);
    const entry = this.memoryCache.get(key);
    return entry ? entry.embedding : undefined;
  }

  set(query: string, embedding: number[]): void {
    const key = this.hashQuery(query);
    this.memoryCache.set(key, {
      query: query.trim(),
      embedding,
      timestamp: Date.now(),
    });
  }

  get size(): number {
    return this.memoryCache.size;
  }
}
