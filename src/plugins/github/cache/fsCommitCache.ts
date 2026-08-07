import fs from 'node:fs/promises';
import path from 'node:path';
import { ICommitCache } from './cacheInterface.js';
import { CollectorConfig } from '../config/collectorConfig.js';

/**
 * FsCommitCache Responsibility:
 * Persistent disk-backed cache for tracking repository commit SHAs to avoid
 * re-downloading unchanged repositories across pipeline runs.
 */
export class FsCommitCache implements ICommitCache {
  private readonly cacheFilePath: string;
  private cacheMap: Map<string, string> = new Map();
  private loaded = false;

  constructor(private readonly config: CollectorConfig) {
    this.cacheFilePath = path.join(config.cacheDir, 'commit_cache.json');
  }

  public async getCommitSha(repository: string): Promise<string | null> {
    await this.ensureLoaded();
    return this.cacheMap.get(repository.toLowerCase()) || null;
  }

  public async setCommitSha(repository: string, commitSha: string): Promise<void> {
    await this.ensureLoaded();
    this.cacheMap.set(repository.toLowerCase(), commitSha);
    await this.save();
  }

  public async hasChanged(repository: string, latestSha: string): Promise<boolean> {
    if (this.config.forceRefresh) return true;
    const cachedSha = await this.getCommitSha(repository);
    if (!cachedSha) return true; // New repo
    return cachedSha !== latestSha;
  }

  public async clear(): Promise<void> {
    this.cacheMap.clear();
    try {
      await fs.unlink(this.cacheFilePath);
    } catch {
      // Ignore file not found errors
    }
  }

  private async ensureLoaded(): Promise<void> {
    if (this.loaded) return;
    this.loaded = true;

    try {
      const data = await fs.readFile(this.cacheFilePath, 'utf-8');
      const json = JSON.parse(data) as Record<string, string>;
      this.cacheMap = new Map(Object.entries(json).map(([k, v]) => [k.toLowerCase(), v]));
    } catch {
      this.cacheMap = new Map();
    }
  }

  private async save(): Promise<void> {
    try {
      const dir = path.dirname(this.cacheFilePath);
      await fs.mkdir(dir, { recursive: true });

      const obj: Record<string, string> = {};
      for (const [k, v] of this.cacheMap.entries()) {
        obj[k] = v;
      }

      await fs.writeFile(this.cacheFilePath, JSON.stringify(obj, null, 2), 'utf-8');
    } catch (err) {
      console.warn(`[FsCommitCache Warning] Failed to write cache to file "${this.cacheFilePath}":`, err);
    }
  }
}
