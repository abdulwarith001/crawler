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
