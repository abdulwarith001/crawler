import fs from 'node:fs/promises';
import { createWriteStream, WriteStream } from 'node:fs';
import path from 'node:path';
import { TransformedCpDocument, TransformedCpDocumentSchema } from '../types/index.js';

export class CpJsonlWriter {
  private writeStream: WriteStream | null = null;

  constructor(private readonly outputPath = 'output/transformed/cp.jsonl') {}

  public async open(): Promise<void> {
    await fs.mkdir(path.dirname(this.outputPath), { recursive: true });
    this.writeStream = createWriteStream(this.outputPath, { flags: 'w', encoding: 'utf-8' });
  }

  public async writeRecord(doc: TransformedCpDocument): Promise<void> {
    if (!this.writeStream) {
      await this.open();
    }
    const validated = TransformedCpDocumentSchema.parse(doc);
    const line = JSON.stringify(validated) + '\n';
    if (!this.writeStream!.write(line)) {
      await new Promise<void>((resolve) => {
        this.writeStream!.once('drain', () => resolve());
      });
    }
  }

  public async close(): Promise<void> {
    if (this.writeStream) {
      await new Promise<void>((resolve, reject) => {
        this.writeStream!.end((err?: Error | null) => {
          if (err) reject(err);
          else resolve();
        });
      });
      this.writeStream = null;
    }
  }
}
