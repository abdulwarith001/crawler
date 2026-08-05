import * as fs from 'node:fs/promises';
import * as path from 'node:path';

/**
 * EmbeddingReader responsibility:
 * Reads cleaned JSON dataset files from disk and returns parsed record arrays.
 */
export class EmbeddingReader {
  async read<T = Record<string, unknown>>(filePath: string): Promise<T[]> {
    const absolutePath = path.isAbsolute(filePath) ? filePath : path.join(process.cwd(), filePath);

    try {
      const content = await fs.readFile(absolutePath, 'utf-8');
      const parsed = JSON.parse(content);

      if (!Array.isArray(parsed)) {
        throw new Error(`File content at "${filePath}" is not a valid JSON array.`);
      }

      return parsed as T[];
    } catch (err: any) {
      if (err.code === 'ENOENT') {
        throw new Error(`Cleaned dataset file not found at "${filePath}"`);
      }
      throw err;
    }
  }
}
