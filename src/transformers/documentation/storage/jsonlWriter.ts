import fs from 'node:fs/promises';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedDocDoc, TransformedDocDocSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted documentation JSON datasets from output/extracted/documentation/
 * and writes validated TransformedDocDoc JSONL lines to output/transformed/documentation/{slug}.jsonl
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
   * Validates and writes TransformedDocDoc object to output/transformed/documentation/{slug}.jsonl
   * and appends to output/transformed/documentation.jsonl.
   *
   * @param document TransformedDocDoc object
   * @returns Output JSONL file path written
   */
  public async writeDocumentJSONL(document: TransformedDocDoc): Promise<string> {
    const validated = TransformedDocDocSchema.parse(document);
    await fs.mkdir(this.outputDir, { recursive: true });

    const safeSlug = validated.title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
    const individualFilePath = path.join(this.outputDir, `${safeSlug || 'doc'}.jsonl`);

    const jsonLine = JSON.stringify(validated) + '\n';
    if (!this.seenFiles.has(individualFilePath)) {
      await fs.writeFile(individualFilePath, jsonLine, 'utf-8');
      this.seenFiles.add(individualFilePath);
    } else {
      await fs.appendFile(individualFilePath, jsonLine, 'utf-8');
    }

    // Also append to consolidated documentation.jsonl in output/transformed/
    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'documentation.jsonl');
    if (!this.seenFiles.has(consolidatedFilePath)) {
      await fs.writeFile(consolidatedFilePath, jsonLine, 'utf-8');
      this.seenFiles.add(consolidatedFilePath);
    } else {
      await fs.appendFile(consolidatedFilePath, jsonLine, 'utf-8');
    }

    return individualFilePath;
  }
}
