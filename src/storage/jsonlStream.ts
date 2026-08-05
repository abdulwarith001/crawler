import * as fs from 'node:fs';
import * as fsPromises from 'node:fs/promises';
import * as path from 'node:path';
import * as readline from 'node:readline';

/**
 * JsonlStreamWriter responsibility:
 * Streams individual JSON records to disk line-by-line (.jsonl format).
 * Keeps RAM usage near 0 MB regardless of dataset size.
 */
export class JsonlStreamWriter {
  private filePath: string;
  private writeStream: fs.WriteStream | null = null;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  async init(): Promise<void> {
    await fsPromises.mkdir(path.dirname(this.filePath), { recursive: true });
    this.writeStream = fs.createWriteStream(this.filePath, { flags: 'a', encoding: 'utf-8' });
  }

  writeRecord<T>(record: T): void {
    if (!this.writeStream) {
      throw new Error(`JsonlStreamWriter not initialized. Call init() first.`);
    }
    const line = JSON.stringify(record) + '\n';
    this.writeStream.write(line);
  }

  async close(): Promise<void> {
    if (this.writeStream) {
      await new Promise<void>((resolve) => {
        this.writeStream?.end(() => resolve());
      });
      this.writeStream = null;
    }
  }
}

/**
 * JsonlStreamReader responsibility:
 * Reads a .jsonl file line-by-line without loading the entire file into JS memory.
 */
export class JsonlStreamReader {
  private filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  async *readLines<T = any>(): AsyncGenerator<T, void, unknown> {
    try {
      await fsPromises.access(this.filePath);
    } catch {
      return;
    }

    const fileStream = fs.createReadStream(this.filePath, { encoding: 'utf-8' });
    const rl = readline.createInterface({
      input: fileStream,
      crlfDelay: Infinity,
    });

    let objectBuffer = '';
    let depth = 0;
    let inString = false;
    let escaped = false;

    for await (const line of rl) {
      let trimmed = line.trim();
      if (!trimmed) continue;

      // Fast-path: single-line JSON object (.jsonl or single-line item in array)
      if (depth === 0) {
        if (trimmed === '[' || trimmed === ']' || trimmed === '],') continue;
        if (trimmed.endsWith(',')) {
          trimmed = trimmed.slice(0, -1).trim();
        }
        if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
          try {
            yield JSON.parse(trimmed) as T;
            continue;
          } catch {
            // Fall back to multi-line object accumulator if single-line parse fails
          }
        }
      }

      // Multi-line JSON object accumulator state machine
      for (let i = 0; i < line.length; i++) {
        const char = line[i];

        if (inString) {
          objectBuffer += char;
          if (escaped) {
            escaped = false;
          } else if (char === '\\') {
            escaped = true;
          } else if (char === '"') {
            inString = false;
          }
        } else {
          if (char === '"') {
            inString = true;
            objectBuffer += char;
          } else if (char === '{') {
            depth++;
            objectBuffer += char;
          } else if (char === '}') {
            depth--;
            objectBuffer += char;
            if (depth === 0) {
              try {
                const parsed = JSON.parse(objectBuffer) as T;
                yield parsed;
              } catch {
                // Ignore parse errors on corrupt object
              }
              objectBuffer = '';
            }
          } else if (depth > 0) {
            objectBuffer += char;
          }
        }
      }

      if (depth > 0) {
        objectBuffer += '\n';
      }
    }
  }

  async readAll<T = any>(): Promise<T[]> {
    const items: T[] = [];
    for await (const item of this.readLines<T>()) {
      items.push(item);
    }
    return items;
  }
}
