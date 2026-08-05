import * as crypto from 'node:crypto';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';

export interface EmbeddingCacheConfig {
  cachePath?: string; // Default: 'output/.embedding_cache.json'
}

/**
 * EmbeddingCache responsibility:
 * Caches vector embeddings using SHA-256 text hashes to avoid redundant local model execution.
 */
export class EmbeddingCache {
  private cacheMap: Map<string, number[]> = new Map();
  private cacheFilePath: string;
  private isLoaded: boolean = false;

  constructor(config: EmbeddingCacheConfig = {}) {
    this.cacheFilePath = config.cachePath || path.join(process.cwd(), 'output', '.embedding_cache.json');
  }

  /**
   * Computes a deterministic SHA-256 hash for a given text string.
   */
  hashText(text: string): string {
    return crypto.createHash('sha256').update(text).digest('hex');
  }

  /**
   * Loads cached vectors from disk into memory.
   */
  async load(): Promise<void> {
    if (this.isLoaded) return;

    try {
      const data = await fs.readFile(this.cacheFilePath, 'utf-8');
      const json = JSON.parse(data) as Record<string, number[]>;

      this.cacheMap.clear();
      for (const [hash, vec] of Object.entries(json)) {
        if (Array.isArray(vec)) {
          this.cacheMap.set(hash, vec);
        }
      }
    } catch {
      // If file does not exist or is invalid, start with an empty cache
      this.cacheMap.clear();
    } finally {
      this.isLoaded = true;
    }
  }

  /**
   * Checks if an embedding exists in cache for the text.
   */
  has(text: string): boolean {
    const hash = this.hashText(text);
    return this.cacheMap.has(hash);
  }

  /**
   * Retrieves cached vector embedding for text, or null if miss.
   */
  get(text: string): number[] | null {
    const hash = this.hashText(text);
    return this.cacheMap.get(hash) ?? null;
  }

  /**
   * Stores vector embedding in cache memory.
   */
  set(text: string, embedding: number[]): void {
    const hash = this.hashText(text);
    this.cacheMap.set(hash, embedding);
  }

  /**
   * Persists cache memory to disk JSON file.
   */
  async save(): Promise<void> {
    try {
      const dir = path.dirname(this.cacheFilePath);
      await fs.mkdir(dir, { recursive: true });

      const obj: Record<string, number[]> = {};
      for (const [hash, vec] of this.cacheMap.entries()) {
        obj[hash] = vec;
      }

      await fs.writeFile(this.cacheFilePath, JSON.stringify(obj, null, 2), 'utf-8');
    } catch (err: any) {
      console.warn(`[EmbeddingCache] Failed to save cache file: ${err.message}`);
    }
  }

  /**
   * Returns current cache entry count.
   */
  size(): number {
    return this.cacheMap.size;
  }
}
