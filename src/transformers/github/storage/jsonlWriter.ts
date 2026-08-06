import fs from 'node:fs/promises';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedDocument, TransformedDocumentSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted GitHub JSON datasets from output/extracted/github/
 * and writes validated TransformedDocument JSONL lines to output/transformed/github/{slug}.jsonl
 * and output/transformed/github.jsonl.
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
   * Scans input directory for extracted GitHub JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["abdulwarith001_nova.json"])
   */
  public async listExtractedDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json'));
    } catch {
      return [];
    }
  }

  /**
   * Reads extracted dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readExtractedDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  /**
   * Validates and writes TransformedDocument object to output/transformed/github/{slug}.jsonl
   * and optionally appends to output/transformed/github.jsonl.
   *
   * @param document TransformedDocument object
   * @returns Output JSONL file path written
   */
  public async writeDocumentJSONL(document: TransformedDocument): Promise<string> {
    const validated = TransformedDocumentSchema.parse(document);
    await fs.mkdir(this.outputDir, { recursive: true });

    const safeSlug = validated.repository.replace(/[^a-zA-Z0-9_-]+/g, '_').toLowerCase();
    const individualFilePath = path.join(this.outputDir, `${safeSlug}.jsonl`);

    const jsonLine = JSON.stringify(validated) + '\n';
    if (!this.seenFiles.has(individualFilePath)) {
      await fs.writeFile(individualFilePath, jsonLine, 'utf-8');
      this.seenFiles.add(individualFilePath);
    } else {
      await fs.appendFile(individualFilePath, jsonLine, 'utf-8');
    }

    // Also append to consolidated github.jsonl in output/transformed/
    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'github.jsonl');
    if (!this.seenFiles.has(consolidatedFilePath)) {
      await fs.writeFile(consolidatedFilePath, jsonLine, 'utf-8');
      this.seenFiles.add(consolidatedFilePath);
    } else {
      await fs.appendFile(consolidatedFilePath, jsonLine, 'utf-8');
    }

    return individualFilePath;
  }
}
