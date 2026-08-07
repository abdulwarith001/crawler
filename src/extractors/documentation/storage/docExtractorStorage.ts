import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedDocDataset, ExtractedDocDatasetSchema } from '../types/index.js';
import pLimit from 'p-limit';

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
   * Streams raw documentation pages from disk line-by-line with minimal RAM footprint.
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
      const pages = Array.isArray(data) ? data : Array.isArray(data.pages) ? data.pages : [data];
      for (const p of pages) {
        yield p;
      }
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
    }
  }

  /**
   * Reads raw documentation dataset from disk using streaming for large files.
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
        const pages: any[] = [];

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              pages.push(JSON.parse(line));
            } catch {
              // Ignore incomplete lines from interrupted writes
            }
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

      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
      return null;
    }
  }

  /**
   * Appends an ExtractedDocDataset page payload directly to output/extracted/documentation/{domainSlug}.jsonl.
   *
   * @param dataset ExtractedDocDataset object
   * @param domainSlug Domain slug string (e.g. "developer_mozilla_org")
   */
  public async appendExtractedDataset(dataset: ExtractedDocDataset, domainSlug: string): Promise<string> {
    const validated = ExtractedDocDatasetSchema.parse(dataset);
    const cleanSlug = domainSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    await fs.mkdir(this.outputDir, { recursive: true });

    const filePath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    const line = JSON.stringify(validated) + '\n';
    await fs.appendFile(filePath, line, 'utf-8');

    return filePath;
  }

  /**
   * Reads previously extracted URLs from output/extracted/documentation/{domainSlug}.jsonl for resume support.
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
            if (parsed.page && parsed.page.url) {
              extractedUrls.add(parsed.page.url.toLowerCase());
            }
          } catch {}
        }
      }
    } catch {}

    // 2. Read URLs from individual .json files from previous runs in parallel
    try {
      const files = await fs.readdir(this.outputDir);
      const prefix = `${cleanSlug}_`;
      const domainJsonFiles = files.filter((f) => f.startsWith(prefix) && f.endsWith('.json'));

      const readLimit = pLimit(128);
      const readTasks = domainJsonFiles.map((f) =>
        readLimit(async () => {
          try {
            const content = await fs.readFile(path.join(this.outputDir, f), 'utf-8');
            const match = content.match(/"url"\s*:\s*"([^"]+)"/);
            if (match && match[1]) {
              extractedUrls.add(match[1].toLowerCase());
            }
          } catch {}
        })
      );

      await Promise.all(readTasks);
    } catch {}

    return extractedUrls;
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
