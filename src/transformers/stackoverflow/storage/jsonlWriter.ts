import fs from 'node:fs/promises';
import path from 'node:path';
import { TransformerConfig } from '../config/transformerConfig.js';
import { TransformedStackDoc, TransformedStackDocSchema } from '../types/index.js';

/**
 * JSONLWriter Subsystem:
 * Reads extracted Stack Overflow JSON datasets from output/extracted/stackoverflow/
 * and writes validated TransformedStackDoc JSONL lines to output/transformed/stackoverflow/{question_id}.jsonl
 * and output/transformed/stackoverflow.jsonl.
 */
export class JSONLWriter {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: TransformerConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for extracted Stack Overflow JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["1049800.json"])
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
   * Validates and writes TransformedStackDoc object to output/transformed/stackoverflow/{question_id}.jsonl
   * and appends to output/transformed/stackoverflow.jsonl.
   *
   * @param document TransformedStackDoc object
   * @returns Output JSONL file path written
   */
  public async writeDocumentJSONL(document: TransformedStackDoc): Promise<string> {
    const validated = TransformedStackDocSchema.parse(document);
    await fs.mkdir(this.outputDir, { recursive: true });

    const safeSlug = String(validated.questionId).replace(/[^a-zA-Z0-9_-]+/g, '_').toLowerCase();
    const individualFilePath = path.join(this.outputDir, `${safeSlug || 'question'}.jsonl`);

    const jsonLine = JSON.stringify(validated) + '\n';
    await fs.writeFile(individualFilePath, jsonLine, 'utf-8');

    // Also append to consolidated stackoverflow.jsonl in output/transformed/
    const parentTransformedDir = path.dirname(this.outputDir);
    const consolidatedFilePath = path.join(parentTransformedDir, 'stackoverflow.jsonl');
    await fs.appendFile(consolidatedFilePath, jsonLine, 'utf-8');

    return individualFilePath;
  }
}
