import * as fs from 'node:fs/promises';
import { CrawledPage } from '../types/index.js';
import { JsonlStreamReader } from './jsonlStream.js';

/**
 * JsonReader responsibility:
 * Reads and parses crawler output JSON files into strongly-typed CrawledPage objects.
 */
export class JsonReader {
  /**
   * Streams JSON records line-by-line using an async generator for low RAM usage.
   *
   * @param filePath Path to the .jsonl dataset file
   */
  static async *readLines<T = CrawledPage>(filePath: string): AsyncGenerator<T, void, unknown> {
    if (!filePath || typeof filePath !== 'string') {
      throw new Error('JsonReader requires a valid file path string');
    }
    const reader = new JsonlStreamReader(filePath);
    for await (const record of reader.readLines<T>()) {
      yield record;
    }
  }

  /**
   * Reads a JSON dataset file produced by the web crawler into memory.
   *
   * @param filePath Absolute or relative path to the crawler JSON file
   * @returns Array of CrawledPage records
   */
  static async read(filePath: string): Promise<CrawledPage[]> {
    if (!filePath || typeof filePath !== 'string') {
      throw new Error('JsonReader requires a valid file path string');
    }

    try {
      if (filePath.endsWith('.jsonl') || filePath.endsWith('.tmp.jsonl')) {
        const reader = new JsonlStreamReader(filePath);
        return await reader.readAll<CrawledPage>();
      }

      try {
        const content = await fs.readFile(filePath, 'utf-8');
        const trimmed = content.trim();

        const parsed = JSON.parse(trimmed);
        if (!Array.isArray(parsed)) {
          throw new Error(`Invalid crawler output file at ${filePath}: expected a JSON array`);
        }

        return parsed as CrawledPage[];
      } catch (readErr: any) {
        if (readErr instanceof Error && readErr.message.includes('expected a JSON array')) {
          throw readErr;
        }
        // Fallback to streaming reader for files > 2 GiB or large buffers
        const reader = new JsonlStreamReader(filePath);
        const records = await reader.readAll<CrawledPage>();
        if (records.length > 0) {
          return records;
        }
        throw readErr;
      }
    } catch (err: unknown) {
      if (err instanceof Error) {
        throw new Error(`Failed to read crawler dataset from ${filePath}: ${err.message}`);
      }
      throw new Error(`Failed to read crawler dataset from ${filePath}`);
    }
  }
}

