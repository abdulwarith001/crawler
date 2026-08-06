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
   * Loads an existing seed dataset from disk if present.
   *
   * @param seed Seed topic string or name
   * @returns RawWikiDataset or null if not found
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
