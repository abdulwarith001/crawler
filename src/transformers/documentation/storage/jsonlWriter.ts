import fs from 'node:fs/promises';
import { createReadStream, existsSync } from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedDocDoc, TransformedDocDocSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted documentation JSON datasets from output/extracted/documentation/
 * and writes validated TransformedDocDoc JSONL lines to output/transformed/documentation/{domain}.jsonl
 * and output/transformed/documentation.jsonl.
 */
export class JSONLWriter {
  private readonly inputDir: string;
  private readonly outputDir: string;
  private readonly seenFiles = new Set<string>();

  constructor(config: TransformerConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for extracted documentation JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["express_app_use.json"])
   */
  public async listExtractedDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl'));
    } catch {
      return [];
    }
  }

  /**
   * Checks if an extracted dataset has already been transformed to output/transformed/documentation/{cleanSlug}.jsonl.
   * Enables resume support if interrupted.
   *
   * @param filename Extracted dataset filename (e.g. "developer_mozilla_org.jsonl")
   * @returns Boolean true if already fully transformed on disk
   */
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

  /**
   * Reads extracted dataset from disk (.json or .jsonl).
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @returns Parsed JSON object/array or null if not found
   */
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

  /**
   * Streams a JSONL dataset file line-by-line, invoking onBatch for every chunk of items.
   * Memory efficient streaming for large datasets like rust-lang (100,000+ lines).
   *
   * @param filename .jsonl or .json filename
   * @param batchSize Chunk size (default 2000)
   * @param onBatch Async callback to handle items chunk
   */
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

    // For standard JSON files
    const rawData = await this.readExtractedDataset(filename);
    if (!rawData) return 0;

    const pages = Array.isArray(rawData)
      ? rawData
      : Array.isArray(rawData.pages)
      ? rawData.pages
      : [rawData];

    for (let i = 0; i < pages.length; i += batchSize) {
      const chunk = pages.slice(i, i + batchSize);
      await onBatch(chunk);
      totalItems += chunk.length;
    }

    return totalItems;
  }

  /**
   * Validates and writes TransformedDocDoc object to output/transformed/documentation/{slug}.jsonl
   * and appends to output/transformed/documentation.jsonl.
   *
   * @param document TransformedDocDoc object
   * @returns Output JSONL file path written
   */
  public async writeDocumentJSONL(document: TransformedDocDoc): Promise<string> {
    return (await this.writeBatchJSONL([document]))[0] || '';
  }

  /**
   * Validates and writes a batch of TransformedDocDoc objects to output/transformed/documentation/{domain}.jsonl
   * and appends to output/transformed/documentation.jsonl in high-throughput chunked I/O.
   *
   * @param documents Array of TransformedDocDoc objects
   * @param datasetFilename Optional raw dataset filename (e.g. "developer_mozilla_org.jsonl") for dataset file grouping
   * @returns Output JSONL file paths written
   */
  public async writeBatchJSONL(documents: TransformedDocDoc[], datasetFilename?: string): Promise<string[]> {
    if (documents.length === 0) return [];
    await fs.mkdir(this.outputDir, { recursive: true });

    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'documentation.jsonl');

    const fileChunksMap = new Map<string, string[]>();
    const consolidatedLines: string[] = [];
    const writtenPaths: string[] = [];

    const defaultSlug = datasetFilename
      ? datasetFilename.replace(/\.(json|jsonl)$/i, '').replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase()
      : '';

    for (const doc of documents) {
      const validated = TransformedDocDocSchema.parse(doc);
      const titleSlug = validated.title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
      const fileSlug = defaultSlug || titleSlug || 'doc';
      const targetFilePath = path.join(this.outputDir, `${fileSlug}.jsonl`);

      const jsonLine = JSON.stringify(validated);
      consolidatedLines.push(jsonLine);
      writtenPaths.push(targetFilePath);

      if (!fileChunksMap.has(targetFilePath)) {
        fileChunksMap.set(targetFilePath, []);
      }
      fileChunksMap.get(targetFilePath)!.push(jsonLine);
    }

    // High-throughput batch write for domain dataset JSONL files
    for (const [filePath, lines] of fileChunksMap.entries()) {
      const chunkContent = lines.join('\n') + '\n';
      if (!this.seenFiles.has(filePath)) {
        await fs.writeFile(filePath, chunkContent, 'utf-8');
        this.seenFiles.add(filePath);
      } else {
        await fs.appendFile(filePath, chunkContent, 'utf-8');
      }
    }

    // Append batch chunk to consolidated documentation.jsonl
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
