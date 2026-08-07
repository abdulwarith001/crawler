import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiCrawlConfig } from '../config/wikiConfig.js';
import { RawWikiDataset, RawWikiDatasetSchema } from '../types/index.js';

/**
 * WikiStorage Subsystem:
 * Manages raw JSON dataset exports for Wikipedia seeds at output/wikipedia/{seed}.json.
 */
export class WikiStorage {
  private readonly outputDir: string;

  constructor(config: WikiCrawlConfig) {
    this.outputDir = config.outputDir;
  }

  /**
   * Sanitizes seed topic string into clean filename slug (e.g. "Artificial intelligence" -> "artificial_intelligence").
   */
  public getSeedSlug(seed: string): string {
    return seed.toLowerCase().trim().replace(/[^a-z0-9]/g, '_').replace(/_+/g, '_');
  }

  /**
   * Generates output JSON file path for a seed topic.
   */
  public getFilePath(seed: string): string {
    const slug = this.getSeedSlug(seed);
    return path.join(this.outputDir, `${slug}.json`);
  }

  /**
   * Validates and persists a RawWikiDataset to disk.
   *
   * @param dataset RawWikiDataset object
   * @returns Target output file path written
   */
  public async saveDataset(dataset: RawWikiDataset): Promise<string> {
    const validated = RawWikiDatasetSchema.parse(dataset);
    const filePath = this.getFilePath(validated.seed);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }

  /**
   * Appends scraped articles incrementally to disk as JSON Lines (.jsonl).
   */
  public async appendArticles(seed: string, articles: any[]): Promise<void> {
    if (articles.length === 0) return;
    await fs.mkdir(this.outputDir, { recursive: true });
    const slug = this.getSeedSlug(seed);
    const filePath = path.join(this.outputDir, `${slug}.jsonl`);
    const lines = articles.map((a) => JSON.stringify(a)).join('\n') + '\n';
    await fs.appendFile(filePath, lines, 'utf-8');
  }

  /**
   * Finalizes a streamed wiki dataset into a structured JSON file.
   */
  public async saveStreamedDataset(
    seed: string,
    seedUrl: string,
    maxDepth: number,
    articles: any[]
  ): Promise<string> {
    const slug = this.getSeedSlug(seed);
    const jsonlPath = path.join(this.outputDir, `${slug}.jsonl`);

    let allArticles = articles;
    try {
      const content = await fs.readFile(jsonlPath, 'utf-8');
      const jsonlArticles = content
        .split('\n')
        .filter((line) => line.trim().length > 0)
        .map((line) => JSON.parse(line));
      allArticles = jsonlArticles;
    } catch {
      // Fallback to in-memory articles if .jsonl doesn't exist
    }

    const dataset: RawWikiDataset = {
      seed,
      seedUrl,
      totalArticles: allArticles.length,
      collectedAt: new Date().toISOString(),
      articles: allArticles,
    };

    const targetPath = await this.saveDataset(dataset);
    try {
      await fs.unlink(jsonlPath);
    } catch {}

    return targetPath;
  }

  /**
   * Loads an existing seed dataset from disk if present.
   */
  public async loadDataset(seed: string): Promise<RawWikiDataset | null> {
    const filePath = this.getFilePath(seed);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      const raw = JSON.parse(content);
      return RawWikiDatasetSchema.parse(raw);
    } catch {
      return null;
    }
  }
}
