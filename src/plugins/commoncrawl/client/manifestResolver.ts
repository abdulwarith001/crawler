import axios from 'axios';
import zlib from 'zlib';
import readline from 'readline';
import fs from 'fs/promises';
import path from 'path';
import type { CommonCrawlCheckpoint, CommonCrawlConfig } from '../types/index.js';

export class ManifestResolver {
  private config: CommonCrawlConfig;
  private checkpointPath: string;

  constructor(config: CommonCrawlConfig) {
    this.config = config;
    this.checkpointPath = path.join(this.config.outputDir, 'checkpoint.json');
  }

  /**
   * Fetches the official wet.paths.gz manifest from Common Crawl CDN and returns all WET paths.
   */
  public async fetchWetPaths(): Promise<string[]> {
    const manifestUrl = `https://data.commoncrawl.org/crawl-data/${this.config.crawlId}/wet.paths.gz`;
    const response = await axios.get(manifestUrl, {
      responseType: 'stream',
      headers: { 'User-Agent': 'Mozilla/5.0 (CommonCrawl-LLM-Harvester/1.0)' },
      timeout: this.config.requestTimeoutMs,
    });

    const gunzip = zlib.createGunzip();
    const stream = response.data.pipe(gunzip);
    const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

    const paths: string[] = [];
    for await (const line of rl) {
      const trimmed = line.trim();
      if (trimmed.length > 0) {
        paths.push(trimmed);
      }
    }

    return paths;
  }

  /**
   * Loads the existing checkpoint.json if present, or initializes a fresh checkpoint.
   */
  public async loadCheckpoint(): Promise<CommonCrawlCheckpoint> {
    try {
      const raw = await fs.readFile(this.checkpointPath, 'utf-8');
      const checkpoint: CommonCrawlCheckpoint = JSON.parse(raw);
      if (checkpoint.crawlId === this.config.crawlId) {
        return checkpoint;
      }
    } catch {
      // fresh or not found
    }

    return {
      crawlId: this.config.crawlId,
      lastUpdated: new Date().toISOString(),
      completedWetFiles: [],
      totalRecordsProcessed: 0,
      totalDocsRetained: 0,
      totalDocsRejected: 0,
      totalEstimatedTokens: 0,
      currentShardIndex: 1,
    };
  }

  /**
   * Saves updated checkpoint state to disk.
   */
  public async saveCheckpoint(checkpoint: CommonCrawlCheckpoint): Promise<void> {
    checkpoint.lastUpdated = new Date().toISOString();
    await fs.mkdir(this.config.outputDir, { recursive: true });
    await fs.writeFile(this.checkpointPath, JSON.stringify(checkpoint, null, 2), 'utf-8');
  }

  /**
   * Resolves the list of pending WET paths (skipping already completed files from checkpoint).
   */
  public async resolvePendingWetUrls(checkpoint: CommonCrawlCheckpoint): Promise<string[]> {
    const allPaths = await this.fetchWetPaths();
    const completedSet = new Set(checkpoint.completedWetFiles);

    const pending = allPaths
      .filter((p) => !completedSet.has(p))
      .slice(0, this.config.maxWetFiles)
      .map((p) => (p.startsWith('http') ? p : `https://data.commoncrawl.org/${p}`));

    return pending;
  }
}
