import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedDocDataset, ExtractedDocDatasetSchema } from '../types/index.js';

/**
 * DocExtractorStorage Subsystem:
 * Manages scanning raw documentation datasets from output/documentation/ and saving validated extracted JSON
 * records to output/extracted/documentation/{slug}.json.
 */
export class DocExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw documentation JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["nextjs_docs.json"])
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
   * Reads raw documentation dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      if (filename.endsWith('.jsonl')) {
        const lines = content.split('\n').filter((line) => line.trim().length > 0);
        const pages: any[] = [];
        for (const line of lines) {
          try {
            pages.push(JSON.parse(line));
          } catch {
            // Ignore incomplete line from interrupted writes
          }
        }
        const slug = filename.replace('.jsonl', '');
        return {
          domain: slug,
          seedUrl: `https://${slug}`,
          totalPages: pages.length,
          collectedAt: new Date().toISOString(),
          pages,
        };
      }
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  /**
   * Validates and exports ExtractedDocDataset payload to output/extracted/documentation/{slug}.json.
   *
   * @param dataset ExtractedDocDataset object
   * @param slug Target output filename slug
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedDocDataset, slug: string): Promise<string> {
    const validated = ExtractedDocDatasetSchema.parse(dataset);
    const cleanSlug = slug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    const filePath = path.join(this.outputDir, `${cleanSlug}.json`);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }
}
