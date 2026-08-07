import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedWikiDataset, ExtractedWikiDatasetSchema } from '../types/index.js';

/**
 * WikiExtractorStorage Subsystem:
 * Manages scanning raw Wikipedia datasets from output/wikipedia/ and saving validated extracted JSON
 * records to output/extracted/wikipedia/{slug}.json.
 */
export class WikiExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw Wikipedia JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["typescript.json"])
   */
  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl'));
    } catch {
      return [];
    }
  }

  /**
   * Reads raw Wikipedia dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      if (filename.endsWith('.jsonl')) {
        const articles = content
          .split('\n')
          .filter((line) => line.trim().length > 0)
          .map((line) => JSON.parse(line));
        const seed = filename.replace('.jsonl', '').replace(/_/g, ' ');
        return {
          seed,
          seedUrl: `https://en.wikipedia.org/wiki/${seed}`,
          totalArticles: articles.length,
          collectedAt: new Date().toISOString(),
          articles,
        };
      }
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  /**
   * Validates and exports ExtractedWikiDataset payload to output/extracted/wikipedia/{slug}.json.
   *
   * @param dataset ExtractedWikiDataset object
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedWikiDataset): Promise<string> {
    const validated = ExtractedWikiDatasetSchema.parse(dataset);
    const slug = validated.article.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '');

    const filename = `${slug || 'article'}.json`;
    const filePath = path.join(this.outputDir, filename);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }
}
