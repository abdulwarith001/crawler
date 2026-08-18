import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { RawDocDataset } from '../types/index.js';
import { DocCrawlConfig } from '../config/docConfig.js';

/**
 * DocStorage Responsibility:
 * Formats domain slug filenames and persists collected RawDocDataset objects to disk
 * under output/raw/documentation/{domain}.json.
 */
export class DocStorage {
  private readonly outputDir: string;

  constructor(config: DocCrawlConfig) {
    this.outputDir = config.outputDir;
  }

  /**
   * Saves a RawDocDataset object to disk under output/raw/documentation/{domain}.json.
   *
   * @param dataset RawDocDataset instance
   * @returns Path string of the saved JSON file
   */
  public async saveDataset(dataset: RawDocDataset): Promise<string> {
    await fs.mkdir(this.outputDir, { recursive: true });

    const domainSlug = this.getDomainSlug(dataset.seedUrl || dataset.domain);
    const fileName = `${domainSlug}.json`;
    const filePath = path.join(this.outputDir, fileName);

    // Minified write to prevent multi-gigabyte string formatting OOM
    await fs.writeFile(filePath, JSON.stringify(dataset), 'utf-8');
    return filePath;
  }

  /**
   * Generates output JSON file path for a domain slug.
   */
  public getFilePath(domainSlug: string): string {
    return path.join(this.outputDir, `${domainSlug}.json`);
  }

  /**
   * Appends scraped pages incrementally to disk as JSON Lines (.jsonl).
   */
  public async appendPages(domainSlug: string, pages: any[]): Promise<void> {
    if (pages.length === 0) return;
    await fs.mkdir(this.outputDir, { recursive: true });
    const filePath = path.join(this.outputDir, `${domainSlug}.jsonl`);
    const lines = pages.map((p) => JSON.stringify(p)).join('\n') + '\n';
    await fs.appendFile(filePath, lines, 'utf-8');
  }

  /**
   * Reads all previously collected page URLs from raw disk files (.jsonl or .json).
   */
  public async loadExistingUrls(domainSlug: string): Promise<string[]> {
    const urls: Set<string> = new Set();
    const jsonlPath = path.join(this.outputDir, `${domainSlug}.jsonl`);
    const jsonPath = path.join(this.outputDir, `${domainSlug}.json`);

    try {
      if (fsSync.existsSync(jsonlPath)) {
        const fileStream = fsSync.createReadStream(jsonlPath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });
        for await (const line of rl) {
          if (line && line.trim()) {
            try {
              const parsed = JSON.parse(line);
              const u = parsed.url || parsed.link;
              if (u) urls.add(u.toLowerCase());
            } catch {}
          }
        }
      }
    } catch {}

    try {
      if (fsSync.existsSync(jsonPath)) {
        const content = await fs.readFile(jsonPath, 'utf-8');
        const parsed = JSON.parse(content);
        if (parsed && Array.isArray(parsed.pages)) {
          for (const p of parsed.pages) {
            const u = p.url || p.link;
            if (u) urls.add(u.toLowerCase());
          }
        }
      }
    } catch {}

    return Array.from(urls);
  }

  /**
   * Finalizes a streamed dataset into a structured JSON file without loading all HTML into memory at once.
   */
  public async saveStreamedDataset(
    seedUrl: string,
    domain: string,
    crawlDepth: number,
    pages: any[]
  ): Promise<string> {
    const domainSlug = this.getDomainSlug(seedUrl || domain);
    const jsonlPath = path.join(this.outputDir, `${domainSlug}.jsonl`);
    const jsonPath = path.join(this.outputDir, `${domainSlug}.json`);

    await fs.mkdir(this.outputDir, { recursive: true });

    // Stream directly from jsonl into final json format using a write stream
    if (fsSync.existsSync(jsonlPath)) {
      const writeStream = fsSync.createWriteStream(jsonPath, { flags: 'w', encoding: 'utf-8' });
      writeStream.write(`{"domain":${JSON.stringify(domain)},"seedUrl":${JSON.stringify(seedUrl)},"crawlDepth":${crawlDepth},"collectedAt":${JSON.stringify(new Date().toISOString())},"pages":[\n`);

      const fileStream = fsSync.createReadStream(jsonlPath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

      let isFirst = true;
      let pageCount = 0;

      for await (const line of rl) {
        if (line && line.trim()) {
          if (!isFirst) {
            writeStream.write(',\n');
          }
          writeStream.write(line.trim());
          isFirst = false;
          pageCount++;
        }
      }

      writeStream.write(`\n],"totalPages":${pageCount}}`);
      writeStream.end();

      // Wait for writeStream to finish writing and close file descriptor
      await new Promise<void>((resolve, reject) => {
        writeStream.on('finish', () => resolve());
        writeStream.on('error', (err) => reject(err));
      });

      try {
        await fs.unlink(jsonlPath);
      } catch {}

      return jsonPath;
    }

    // If no new pages were collected and JSON already exists, preserve existing dataset!
    if (fsSync.existsSync(jsonPath) && pages.length === 0) {
      return jsonPath;
    }

    // Fallback for direct in-memory pages
    const dataset: RawDocDataset = {
      domain,
      seedUrl,
      totalPages: pages.length,
      collectedAt: new Date().toISOString(),
      pages,
    };
    return await this.saveDataset(dataset);
  }

  /**
   * Extracts clean domain slug string (e.g. "https://nextjs.org/docs" -> "nextjs.org").
   */
  public getDomainSlug(urlOrDomain: string): string {
    try {
      const parsed = new URL(urlOrDomain.startsWith('http') ? urlOrDomain : `https://${urlOrDomain}`);
      return parsed.hostname.toLowerCase().replace(/^www\./, '');
    } catch {
      return urlOrDomain.toLowerCase().replace(/[/\\?%*:|"<>]/g, '_');
    }
  }
}
