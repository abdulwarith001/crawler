import fs from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';

export interface DiscoveredDatasetFile {
  filename: string;
  filePath: string;
  sourceName: string;
}

/**
 * CorpusReader Subsystem:
 * Dynamically discovers validated dataset files in output/validated/ without hardcoding filenames,
 * and reads JSONL records asynchronously.
 */
export class CorpusReader {
  /**
   * Discovers all validated dataset files inside the target directory.
   * Filters out rejected audit logs (rejected.jsonl) and summary reports (validation-report.json).
   *
   * @param inputDir Target validated directory (e.g. 'output/validated')
   * @returns Array of DiscoveredDatasetFile objects
   */
  public async discoverFiles(inputDir = 'output/validated'): Promise<DiscoveredDatasetFile[]> {
    let entries: string[] = [];
    try {
      entries = await fs.readdir(inputDir);
    } catch {
      return [];
    }

    const datasetFiles: DiscoveredDatasetFile[] = [];

    for (const filename of entries) {
      if (
        filename === 'rejected.jsonl' ||
        filename === 'validation-report.json' ||
        filename.startsWith('.')
      ) {
        continue;
      }

      if (filename.endsWith('.jsonl') || filename.endsWith('.json')) {
        const sourceName = filename
          .replace(/\.jsonl$/i, '')
          .replace(/\.json$/i, '')
          .toLowerCase();

        datasetFiles.push({
          filename,
          filePath: path.join(inputDir, filename),
          sourceName,
        });
      }
    }

    return datasetFiles;
  }

  /**
   * Streams and parses JSONL records line-by-line using Node streams.
   * Keeps RAM usage constant (< 50MB) even when reading multi-gigabyte files.
   *
   * @param filePath Path to target file
   * @returns AsyncIterableIterator of record objects
   */
  public async *streamRecords(filePath: string): AsyncIterableIterator<any> {
    try {
      const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
      const rl = readline.createInterface({
        input: fileStream,
        crlfDelay: Infinity,
      });

      for await (const line of rl) {
        if (!line || !line.trim()) continue;
        try {
          yield JSON.parse(line.trim());
        } catch {
          // Ignore corrupted single lines
        }
      }
    } catch {
      return;
    }
  }

  /**
   * Reads and parses JSONL records from a dataset file.
   *
   * @param filePath Path to target file
   * @returns Array of record objects
   */
  public async readRecords(filePath: string): Promise<any[]> {
    const records: any[] = [];
    for await (const record of this.streamRecords(filePath)) {
      records.push(record);
    }
    return records;
  }
}
