import * as fs from 'node:fs/promises';
import * as fsSync from 'node:fs';
import * as path from 'node:path';
import { JsonlStreamReader } from './jsonlStream.js';

/**
 * JsonWriter responsibility:
 * Persists extracted domain datasets to disk as pretty-printed UTF-8 JSON files.
 */
export class JsonWriter {
  /**
   * Writes an array of extracted records to the specified destination path.
   * Automatically creates target parent directories if missing and overwrites existing files.
   *
   * @param filePath Target output path (e.g., 'output/generators.json')
   * @param records Array of extracted records
   */
  static async write<T>(filePath: string, records: T[]): Promise<void> {
    if (!filePath || typeof filePath !== 'string') {
      throw new Error('JsonWriter requires a valid destination file path string');
    }

    const dir = path.dirname(filePath);
    await fs.mkdir(dir, { recursive: true });

    const jsonContent = JSON.stringify(records, null, 2);
    await fs.writeFile(filePath, jsonContent, 'utf-8');
  }

  /**
   * Stream converts a temporary .jsonl file into a pretty-printed standard JSON array file.
   *
   * @param tmpJsonlPath Temporary line-delimited JSON file path
   * @param targetJsonPath Final formatted JSON array file path
   */
  static async convertJsonlToJson(tmpJsonlPath: string, targetJsonPath: string): Promise<void> {
    const dir = path.dirname(targetJsonPath);
    await fs.mkdir(dir, { recursive: true });

    const reader = new JsonlStreamReader(tmpJsonlPath);
    const writeStream = fsSync.createWriteStream(targetJsonPath, { encoding: 'utf-8' });

    writeStream.write('[\n');
    let isFirst = true;
    let count = 0;

    for await (const record of reader.readLines()) {
      count++;
      const formatted = JSON.stringify(record, null, 2).replace(/\n/g, '\n  ');
      if (!isFirst) {
        writeStream.write(',\n  ');
      } else {
        writeStream.write('  ');
        isFirst = false;
      }
      writeStream.write(formatted);

      if (count === 1 || count % 100 === 0) {
        process.stdout.write(`\rFormatting final JSON array: ${count} records converted...`);
      }
    }

    writeStream.write('\n]\n');

    await new Promise<void>((resolve, reject) => {
      writeStream.end((err?: Error) => {
        if (err) reject(err);
        else resolve();
      });
    });

    if (count > 0) {
      process.stdout.write(`\rFormatting final JSON array: ${count} records converted. Done!\n`);
    }

    await fs.rm(tmpJsonlPath, { force: true });
  }
}
