import fs from 'node:fs/promises';
import { createReadStream, createWriteStream, WriteStream } from 'node:fs';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedDocument, TransformedDocumentSchema } from '../types/index.js';

export class JSONLWriter {
  private readonly inputDir: string;
  private readonly outputDir: string;
  private readonly streamsMap = new Map<string, WriteStream>();

  constructor(config: TransformerConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  public async listExtractedDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl')).sort();
    } catch {
      return [];
    }
  }

  public async readExtractedDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      if (filename.endsWith('.jsonl')) {
        const lines = content.split('\n').filter((l) => l.trim().length > 0);
        return lines.map((l) => JSON.parse(l));
      }
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  private getTargetSubDir(): string {
    if (this.outputDir.endsWith('github')) {
      return this.outputDir;
    }
    return path.join(this.outputDir, 'github');
  }

  public async isDatasetTransformed(filename: string): Promise<boolean> {
    const cleanSlug = filename.replace(/\.(json|jsonl)$/i, '').replace(/^github[-_]?/i, '').replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    const subDir = this.getTargetSubDir();
    const targetPath = path.join(subDir, `${cleanSlug}.jsonl`);

    try {
      const stat = await fs.stat(targetPath);
      return stat.size > 0;
    } catch {
      return false;
    }
  }

  public async streamExtractedDataset(
    filename: string,
    batchSize = 2000,
    onBatch: (items: any[]) => Promise<void>
  ): Promise<number> {
    const filePath = path.join(this.inputDir, filename);
    let totalItems = 0;

    if (filename.endsWith('.jsonl')) {
      try {
        const fileStream = createReadStream(filePath, { encoding: 'utf-8', highWaterMark: 64 * 1024 });
        let buffer = '';
        let currentBatch: any[] = [];

        for await (const chunk of fileStream) {
          buffer += chunk;

          let newLineIdx: number;
          while ((newLineIdx = buffer.indexOf('\n')) !== -1) {
            const line = buffer.slice(0, newLineIdx);
            buffer = buffer.slice(newLineIdx + 1);

            const trimmed = line.trim();
            if (!trimmed || !trimmed.startsWith('{') || !trimmed.endsWith('}')) continue;

            try {
              const parsed = JSON.parse(trimmed);
              currentBatch.push(parsed);
              totalItems++;

              if (currentBatch.length >= batchSize) {
                await onBatch(currentBatch);
                currentBatch = [];
              }
            } catch {}
          }

          if (buffer.length > 10 * 1024 * 1024) {
            buffer = '';
          }
        }

        if (buffer.trim() && buffer.trim().startsWith('{') && buffer.trim().endsWith('}')) {
          try {
            const parsed = JSON.parse(buffer.trim());
            currentBatch.push(parsed);
            totalItems++;
          } catch {}
        }

        if (currentBatch.length > 0) {
          await onBatch(currentBatch);
        }
        return totalItems;
      } catch {
        return totalItems;
      }
    }

    // For standard .json files (each file is a repository object or array of repository objects)
    const rawData = await this.readExtractedDataset(filename);
    if (!rawData) return 0;

    const items = Array.isArray(rawData) ? rawData : [rawData];
    for (let i = 0; i < items.length; i += batchSize) {
      const chunk = items.slice(i, i + batchSize);
      await onBatch(chunk);
      totalItems += chunk.length;
    }

    return totalItems;
  }

  public async writeDocumentJSONL(document: TransformedDocument): Promise<string> {
    const rawSlug = (document.repository || document.id || 'abdulwarith001_nova').replace(/^github[-_]?/i, '');
    const cleanSlug = rawSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    const writtenPath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    await fs.mkdir(path.dirname(writtenPath), { recursive: true });
    const validated = TransformedDocumentSchema.parse(document);
    await fs.writeFile(writtenPath, JSON.stringify(validated) + '\n', 'utf-8');
    return writtenPath;
  }

  public async writeBatchJSONL(documents: TransformedDocument[], filenameSlug?: string): Promise<string[]> {
    if (!documents || documents.length === 0) return [];

    const cleanSlug = (filenameSlug || 'github')
      .replace(/\.(json|jsonl)$/i, '')
      .replace(/^github[-_]?/i, '')
      .replace(/[^a-zA-Z0-9_-]/g, '_')
      .toLowerCase();

    const subDir = this.getTargetSubDir();
    await fs.mkdir(subDir, { recursive: true });
    const domainFilePath = path.join(subDir, `${cleanSlug}.jsonl`);

    let domainStream = this.streamsMap.get(cleanSlug);
    if (!domainStream) {
      domainStream = createWriteStream(domainFilePath, { flags: 'a', encoding: 'utf-8' });
      this.streamsMap.set(cleanSlug, domainStream);
    }

    const validatedLines: string[] = [];
    for (const doc of documents) {
      const validated = TransformedDocumentSchema.parse(doc);
      validatedLines.push(JSON.stringify(validated));
    }

    const payload = validatedLines.join('\n') + '\n';
    await new Promise<void>((resolve, reject) => {
      domainStream!.write(payload, (err) => {
        if (err) reject(err);
        else resolve();
      });
    });

    return [domainFilePath];
  }

  public async closeStreams(): Promise<void> {
    for (const [_, stream] of this.streamsMap.entries()) {
      await new Promise<void>((resolve) => {
        stream.end(() => resolve());
      });
    }
    this.streamsMap.clear();
  }
}
