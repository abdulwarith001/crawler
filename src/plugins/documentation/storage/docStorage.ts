import fs from 'node:fs/promises';
import path from 'node:path';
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

    await fs.writeFile(filePath, JSON.stringify(dataset, null, 2), 'utf-8');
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
   * Finalizes a streamed dataset into a structured JSON file.
   */
  public async saveStreamedDataset(
    seedUrl: string,
    domain: string,
    crawlDepth: number,
    pages: any[]
  ): Promise<string> {
    const domainSlug = this.getDomainSlug(seedUrl || domain);
    const jsonlPath = path.join(this.outputDir, `${domainSlug}.jsonl`);

    let allPages = pages;
    try {
      const content = await fs.readFile(jsonlPath, 'utf-8');
      const jsonlPages = content
        .split('\n')
        .filter((line) => line.trim().length > 0)
        .map((line) => JSON.parse(line));
      allPages = jsonlPages;
    } catch {
      // Fallback to in-memory pages if .jsonl doesn't exist
    }

    const dataset: RawDocDataset = {
      domain,
      seedUrl,
      totalPages: allPages.length,
      collectedAt: new Date().toISOString(),
      pages: allPages,
    };

    const targetPath = await this.saveDataset(dataset);
    try {
      await fs.unlink(jsonlPath);
    } catch {}

    return targetPath;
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
