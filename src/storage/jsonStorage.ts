import * as fs from 'node:fs';
import * as fsPromises from 'node:fs/promises';
import * as path from 'node:path';
import { CrawledPage } from '../types/index.js';
import { IStorage } from './storage.js';
import { JsonlStreamWriter, JsonlStreamReader } from './jsonlStream.js';

export interface JsonStorageOptions {
  outputPath?: string;
  saveHtml?: boolean;
}

/**
 * JsonStorage responsibility:
 * Streams crawled page data line-by-line to disk without keeping pages in JS memory (RAM).
 */
export class JsonStorage implements IStorage {
  private outputPath: string;
  private saveHtml: boolean;
  private streamWriter: JsonlStreamWriter | null = null;
  private isInitialized = false;
  private count = 0;

  constructor(options: JsonStorageOptions = {}) {
    if (options.outputPath) {
      this.outputPath = options.outputPath;
    } else {
      const timestamp = new Date().toISOString().replace(/:/g, '-').replace(/\..+/, '');
      this.outputPath = path.join(process.cwd(), 'output', `crawl_${timestamp}.json`);
    }
    this.saveHtml = options.saveHtml ?? true;
  }

  getOutputPath(): string {
    return this.outputPath;
  }

  private async ensureInit(): Promise<void> {
    if (this.isInitialized) return;

    const jsonlPath = this.outputPath.endsWith('.jsonl')
      ? this.outputPath
      : `${this.outputPath}.tmp.jsonl`;

    this.streamWriter = new JsonlStreamWriter(jsonlPath);
    await this.streamWriter.init();
    this.isInitialized = true;
  }

  async savePage(page: CrawledPage): Promise<void> {
    await this.ensureInit();

    const pageToStore: CrawledPage = {
      ...page,
      html: this.saveHtml ? page.html : null,
    };

    this.streamWriter?.writeRecord(pageToStore);
    this.count++;
  }

  async saveMany(pages: CrawledPage[]): Promise<void> {
    for (const page of pages) {
      await this.savePage(page);
    }
  }

  async finish(): Promise<void> {
    if (this.streamWriter) {
      await this.streamWriter.close();
      this.streamWriter = null;
    }

    // If destination is a standard .json file, stream convert .tmp.jsonl to standard JSON array on disk
    if (this.outputPath.endsWith('.json')) {
      const tmpJsonl = `${this.outputPath}.tmp.jsonl`;

      try {
        await fsPromises.mkdir(path.dirname(this.outputPath), { recursive: true });

        const reader = new JsonlStreamReader(tmpJsonl);
        const writeStream = fs.createWriteStream(this.outputPath, { encoding: 'utf-8' });

        writeStream.write('[\n');
        let isFirst = true;

        for await (const record of reader.readLines()) {
          const formatted = JSON.stringify(record, null, 2).replace(/\n/g, '\n  ');
          if (!isFirst) {
            writeStream.write(',\n  ');
          } else {
            writeStream.write('  ');
            isFirst = false;
          }
          writeStream.write(formatted);
        }

        writeStream.write('\n]\n');

        await new Promise<void>((resolve, reject) => {
          writeStream.end((err?: Error) => {
            if (err) reject(err);
            else resolve();
          });
        });

        // Cleanup temporary jsonl file
        await fsPromises.rm(tmpJsonl, { force: true });
      } catch {
        // If tmp file was not created or conversion failed, write empty array
        await fsPromises.writeFile(this.outputPath, '[]', 'utf-8');
      }
    }
  }

  async getPages(): Promise<CrawledPage[]> {
    if (this.outputPath.endsWith('.jsonl')) {
      const reader = new JsonlStreamReader(this.outputPath);
      return reader.readAll();
    }

    const tmpJsonl = `${this.outputPath}.tmp.jsonl`;
    try {
      const reader = new JsonlStreamReader(tmpJsonl);
      const pages = await reader.readAll();
      if (pages.length > 0) return pages;
    } catch {
      // Ignore
    }

    try {
      const content = await fsPromises.readFile(this.outputPath, 'utf-8');
      return JSON.parse(content);
    } catch {
      return [];
    }
  }
}
