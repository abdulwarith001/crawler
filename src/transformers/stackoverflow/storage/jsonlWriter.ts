import fs from 'node:fs/promises';
import { createReadStream, existsSync } from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedStackDoc, TransformedStackDocSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted Stack Overflow JSON datasets from output/extracted/stackoverflow/
 * and writes validated TransformedStackDoc JSONL lines to output/transformed/stackoverflow/{dataset}.jsonl
 * and output/transformed/stackoverflow.jsonl.
 */
export class JSONLWriter {
  private readonly inputDir: string;
  private readonly outputDir: string;
  private readonly seenFiles = new Set<string>();

  constructor(config: TransformerConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  public async listExtractedDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl'));
    } catch {
      return [];
    }
  }

  public async isDatasetTransformed(filename: string): Promise<boolean> {
    const cleanSlug = filename.replace(/\.(json|jsonl)$/i, '').replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    const targetPath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    try {
      if (!existsSync(targetPath)) return false;
      const stat = await fs.stat(targetPath);
      return stat.size > 0;
    } catch {
      return false;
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

  public async streamExtractedDataset(
    filename: string,
    batchSize = 2000,
    onBatch: (items: any[]) => Promise<void>
  ): Promise<number> {
    const filePath = path.join(this.inputDir, filename);
    let totalItems = 0;

    if (filename.endsWith('.jsonl')) {
      const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

      let currentBatch: any[] = [];
      for await (const line of rl) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const parsed = JSON.parse(trimmed);
          currentBatch.push(parsed);
          totalItems++;

          if (currentBatch.length >= batchSize) {
            await onBatch(currentBatch);
            currentBatch = [];
          }
        } catch {
          // ignore corrupted lines
        }
      }

      if (currentBatch.length > 0) {
        await onBatch(currentBatch);
      }
      return totalItems;
    }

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

  public async writeDocumentJSONL(document: TransformedStackDoc): Promise<string> {
    return (await this.writeBatchJSONL([document]))[0] || '';
  }

  public async writeBatchJSONL(documents: TransformedStackDoc[], datasetFilename?: string): Promise<string[]> {
    if (documents.length === 0) return [];
    await fs.mkdir(this.outputDir, { recursive: true });

    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'stackoverflow.jsonl');

    const fileChunksMap = new Map<string, string[]>();
    const consolidatedLines: string[] = [];
    const writtenPaths: string[] = [];

    const defaultSlug = datasetFilename
      ? datasetFilename.replace(/\.(json|jsonl)$/i, '').replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase()
      : '';

    for (const doc of documents) {
      const validated = TransformedStackDocSchema.parse(doc);
      const rawSlugStr = validated.id ? validated.id.replace(/^stack-/i, '') : validated.title || 'qa';
      const titleSlug = rawSlugStr.toLowerCase().replace(/[^a-zA-Z0-9_]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
      const fileSlug = defaultSlug || titleSlug || 'qa';
      const targetFilePath = path.join(this.outputDir, `${fileSlug}.jsonl`);

      const jsonLine = JSON.stringify(validated);
      consolidatedLines.push(jsonLine);
      writtenPaths.push(targetFilePath);

      if (!fileChunksMap.has(targetFilePath)) {
        fileChunksMap.set(targetFilePath, []);
      }
      fileChunksMap.get(targetFilePath)!.push(jsonLine);
    }

    for (const [filePath, lines] of fileChunksMap.entries()) {
      const chunkContent = lines.join('\n') + '\n';
      if (!this.seenFiles.has(filePath)) {
        await fs.writeFile(filePath, chunkContent, 'utf-8');
        this.seenFiles.add(filePath);
      } else {
        await fs.appendFile(filePath, chunkContent, 'utf-8');
      }
    }

    const consolidatedChunk = consolidatedLines.join('\n') + '\n';
    if (!this.seenFiles.has(consolidatedFilePath)) {
      await fs.writeFile(consolidatedFilePath, consolidatedChunk, 'utf-8');
      this.seenFiles.add(consolidatedFilePath);
    } else {
      await fs.appendFile(consolidatedFilePath, consolidatedChunk, 'utf-8');
    }

    return writtenPaths;
  }
}
