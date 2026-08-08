import { createReadStream } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import { CorpusDocument, CorpusDocumentSchema } from '../../corpus/types/index.js';

/**
 * DedupReader Subsystem:
 * Streams CorpusDocument payloads from validated dataset files (e.g. output/validated/documentation/...) line-by-line using Node streams.
 * Maintains O(1) constant memory footprint regardless of total dataset size.
 */
export class DedupReader {
  /**
   * Recursively discovers all .jsonl file paths within a directory.
   */
  private async getAllJsonlFiles(dirPath: string): Promise<string[]> {
    const jsonlFiles: string[] = [];
    try {
      const entries = await fs.readdir(dirPath, { withFileTypes: true });
      for (const entry of entries) {
        const fullPath = path.join(dirPath, entry.name);
        if (entry.isDirectory()) {
          jsonlFiles.push(...(await this.getAllJsonlFiles(fullPath)));
        } else if (entry.isFile() && entry.name.endsWith('.jsonl')) {
          jsonlFiles.push(fullPath);
        }
      }
    } catch {
      // Return accumulated files on read errors
    }
    return jsonlFiles.sort();
  }

  /**
   * Streams CorpusDocument objects asynchronously from a file or directory of JSONL files.
   *
   * @param inputPath Path to validated JSONL file or directory (e.g. 'output/validated')
   * @returns AsyncIterableIterator of CorpusDocument objects
   */
  public async *streamCorpus(inputPath = 'output/validated'): AsyncIterableIterator<CorpusDocument> {
    try {
      const stat = await fs.stat(inputPath);

      if (stat.isDirectory()) {
        const jsonlFiles = await this.getAllJsonlFiles(inputPath);
        for (const filePath of jsonlFiles) {
          yield* this.streamFile(filePath);
        }
      } else {
        yield* this.streamFile(inputPath);
      }
    } catch {
      return;
    }
  }

  /**
   * Helper generator to stream a single JSONL file line-by-line.
   */
  private async *streamFile(filePath: string): AsyncIterableIterator<CorpusDocument> {
    try {
      const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
      const rl = readline.createInterface({
        input: fileStream,
        crlfDelay: Infinity,
      });

      for await (const line of rl) {
        if (!line || !line.trim()) continue;
        try {
          const raw = JSON.parse(line.trim());
          const doc = CorpusDocumentSchema.parse(raw);
          yield doc;
        } catch {
          // Skip invalid single JSONL lines
        }
      }
    } catch {
      return;
    }
  }
}
