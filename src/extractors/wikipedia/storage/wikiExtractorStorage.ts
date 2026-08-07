import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedWikiDataset, ExtractedWikiDatasetSchema } from '../types/index.js';

import fsSync from 'node:fs';
import readline from 'node:readline';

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
   * Streams raw Wikipedia articles from disk line-by-line with minimal RAM footprint.
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @yields Raw article items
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
      const articles = Array.isArray(data)
        ? data
        : Array.isArray(data.articles)
        ? data.articles
        : [data];
      for (const a of articles) {
        yield a;
      }
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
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
      if (filename.endsWith('.jsonl')) {
        const fileStream = fsSync.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });
        const articles: any[] = [];

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              articles.push(JSON.parse(line));
            } catch {}
          }
        }

        const seed = filename.replace('.jsonl', '').replace(/_/g, ' ');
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
    await fs.appendFile(filePath, line, 'utf-8');

    return filePath;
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
            if (parsed.article && parsed.article.url) {
              extractedUrls.add(parsed.article.url.toLowerCase());
            }
          } catch {}
        }
      }
    } catch {}

    // 2. Read URLs from individual .json files from previous runs
    try {
      const files = await fs.readdir(this.outputDir);
      const prefix = `${cleanSlug}_`;
      const domainJsonFiles = files.filter((f) => f.startsWith(prefix) && f.endsWith('.json'));

      for (const f of domainJsonFiles) {
        try {
          const content = await fs.readFile(path.join(this.outputDir, f), 'utf-8');
          const match = content.match(/"url"\s*:\s*"([^"]+)"/);
          if (match && match[1]) {
            extractedUrls.add(match[1].toLowerCase());
          }
        } catch {}
      }
    } catch {}

    return extractedUrls;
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
