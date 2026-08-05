import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { VectorDocument } from '../types/embedding.js';

/**
 * EmbeddingWriter responsibility:
 * Saves generated vector document arrays to pretty-printed output JSON files.
 */
export class EmbeddingWriter {
  async write(filePath: string, vectorDocs: VectorDocument[]): Promise<void> {
    const absolutePath = path.isAbsolute(filePath) ? filePath : path.join(process.cwd(), filePath);
    const directory = path.dirname(absolutePath);

    await fs.mkdir(directory, { recursive: true });
    const content = JSON.stringify(vectorDocs, null, 2);
    await fs.writeFile(absolutePath, content, 'utf-8');
  }
}
