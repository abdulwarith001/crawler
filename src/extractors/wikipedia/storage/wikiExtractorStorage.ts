import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedWikiDataset, ExtractedWikiDatasetSchema } from '../types/index.js';
import pLimit from 'p-limit';

/**
 * WikiExtractorStorage Subsystem:
 * Manages scanning raw Wikipedia datasets from output/wikipedia/ and saving validated extracted JSON
 * records to output/extracted/wikipedia/{slug}.jsonl.
 */
export class WikiExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;
  private readonly writeLocks = new Map<string, Promise<void>>();

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw Wikipedia JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["computer_science.json"])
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
   * Streams raw Wikipedia pages from disk line-by-line with minimal RAM footprint.
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @yields Raw page items
   */
  public async *streamPages(filename: string): AsyncGenerator<any, void, unknown> {
    const filePath = path.join(this.inputDir, filename);
    try {
      if (filename.endsWith('.jsonl')) {
        const fileStream = fsSync.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              yield JSON.parse(line);
            } catch {
              // Ignore incomplete lines from interrupted writes
            }
          }
        }
        return;
      }

      const content = await fs.readFile(filePath, 'utf-8');
      const data = JSON.parse(content);
      const articles = Array.isArray(data) ? data : Array.isArray(data.articles) ? data.articles : [data];
      for (const a of articles) {
        yield a;
      }
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
    }
  }

  /**
   * Reads raw Wikipedia dataset from disk using streaming for large files.
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      if (filename.endsWith('.jsonl')) {
        const fileStream = fsSync.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });
        const articles: any[] = [];

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              articles.push(JSON.parse(line));
            } catch {
              // Ignore incomplete lines from interrupted writes
            }
          }
        }

        const seed = filename.replace('.jsonl', '');
        return {
          seed,
          seedUrl: `https://en.wikipedia.org/wiki/${seed}`,
          totalArticles: articles.length,
          collectedAt: new Date().toISOString(),
          articles,
        };
      }

      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
      return null;
    }
  }

  /**
   * Appends an ExtractedWikiDataset article payload directly to output/extracted/wikipedia/{slug}.jsonl.
   * Uses serialized write mutex locks to prevent concurrent worker thread line interleaving.
   *
   * @param dataset ExtractedWikiDataset object
   * @param domainSlug Domain slug string
   */
  public async appendExtractedDataset(dataset: ExtractedWikiDataset, domainSlug: string): Promise<string> {
    const validated = ExtractedWikiDatasetSchema.parse(dataset);
    const cleanSlug = domainSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    await fs.mkdir(this.outputDir, { recursive: true });

    const filePath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    const line = JSON.stringify(validated) + '\n';

    const previousLock = this.writeLocks.get(filePath) || Promise.resolve();
    const currentLock = previousLock
      .then(async () => {
        await fs.appendFile(filePath, line, 'utf-8');
      })
      .catch(() => {});

    this.writeLocks.set(filePath, currentLock);
    await currentLock;

    return filePath;
  }

  /**
   * Legacy method for backwards compatibility with tests. Delegated to appendExtractedDataset.
   */
  public async saveExtractedDataset(dataset: ExtractedWikiDataset, domainSlug?: string): Promise<string> {
    const slug = domainSlug || dataset.article?.title || 'wiki';
    return this.appendExtractedDataset(dataset, slug);
  }

  /**
   * Reads previously extracted URLs from disk for Wikipedia resume support.
   */
  public async loadExtractedUrls(domainSlug: string): Promise<Set<string>> {
    const extractedUrls = new Set<string>();
    const cleanSlug = domainSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();

    // 1. Read URLs from domain JSONL file if it exists
    const jsonlPath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    try {
      const fileStream = fsSync.createReadStream(jsonlPath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

      for await (const line of rl) {
        if (line && line.trim().length > 0) {
          try {
            const parsed = JSON.parse(line);
            if (parsed.url) {
              extractedUrls.add(parsed.url.toLowerCase());
            }
          } catch {}
        }
      }
    } catch {}

    // 2. Read URLs from individual .json files from previous runs in parallel
    try {
      const files = await fs.readdir(this.outputDir);
      const targetPrefix = `${cleanSlug}_`;
      const individualFiles = files.filter(
        (f) => f.endsWith('.json') && (f.startsWith(targetPrefix) || !f.includes('_'))
      );

      const limit = pLimit(100);
      const results = await Promise.all(
        individualFiles.map((filename) =>
          limit(async () => {
            try {
              const content = await fs.readFile(path.join(this.outputDir, filename), 'utf-8');
              const parsed = JSON.parse(content);
              if (parsed.url) {
                return parsed.url.toLowerCase();
              }
            } catch {}
            return null;
          })
        )
      );

      for (const url of results) {
        if (url) extractedUrls.add(url);
      }
    } catch {}

    return extractedUrls;
  }
}
