import fs from 'node:fs/promises';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedWikiDoc, TransformedWikiDocSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted Wikipedia JSON datasets from output/extracted/wikipedia/
 * and writes validated TransformedWikiDoc JSONL lines to output/transformed/wikipedia/{slug}.jsonl
 * and output/transformed/wikipedia.jsonl.
 */
export class JSONLWriter {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: TransformerConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for extracted Wikipedia JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["operating_system.json"])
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
   * Validates and writes TransformedWikiDoc object to output/transformed/wikipedia/{slug}.jsonl
   * and appends to output/transformed/wikipedia.jsonl.
   *
   * @param document TransformedWikiDoc object
   * @returns Output JSONL file path written
   */
  public async writeDocumentJSONL(document: TransformedWikiDoc): Promise<string> {
    const validated = TransformedWikiDocSchema.parse(document);
    await fs.mkdir(this.outputDir, { recursive: true });

    const safeSlug = validated.title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
    const individualFilePath = path.join(this.outputDir, `${safeSlug || 'article'}.jsonl`);

    const jsonLine = JSON.stringify(validated) + '\n';
    await fs.writeFile(individualFilePath, jsonLine, 'utf-8');

    // Also append to consolidated wikipedia.jsonl in output/transformed/
    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'wikipedia.jsonl');
    await fs.appendFile(consolidatedFilePath, jsonLine, 'utf-8');

    return individualFilePath;
  }
}
