import * as fs from 'node:fs';
import * as fsPromises from 'node:fs/promises';
import * as path from 'node:path';

/**
 * CorpusWriter responsibility:
 * Streams clean natural language document text blocks to the output corpus file (output/training_corpus.txt).
 */
export class CorpusWriter {
  private outputPath: string;
  private writeStream: fs.WriteStream | null = null;

  constructor(outputPath: string) {
    this.outputPath = outputPath;
  }

  async init(): Promise<void> {
    await fsPromises.mkdir(path.dirname(this.outputPath), { recursive: true });
    this.writeStream = fs.createWriteStream(this.outputPath, { flags: 'w', encoding: 'utf-8' });
  }

  writeBlock(textBlock: string): void {
    if (!this.writeStream) {
      throw new Error('CorpusWriter not initialized. Call init() first.');
    }
    this.writeStream.write(textBlock + '\n');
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
