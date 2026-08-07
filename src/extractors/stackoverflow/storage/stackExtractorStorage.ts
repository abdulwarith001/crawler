import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedStackDataset, ExtractedStackDatasetSchema } from '../types/index.js';

/**
 * StackExtractorStorage Subsystem:
 * Manages scanning raw Stack Overflow datasets from output/stackoverflow/ and saving validated extracted JSON
 * records to output/extracted/stackoverflow/{question_id}.json.
 */
export class StackExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw Stack Overflow JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["reactjs.json"])
   */
  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl'));
    } catch {
      return [];
    }
  }

  /**
   * Reads raw Stack Overflow dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      if (filename.endsWith('.jsonl')) {
        const questions = content
          .split('\n')
          .filter((line) => line.trim().length > 0)
          .map((line) => JSON.parse(line));
        const tag = filename.replace('.jsonl', '');
        return {
          tag,
          totalQuestions: questions.length,
          collectedAt: new Date().toISOString(),
          questions,
        };
      }
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  /**
   * Validates and exports ExtractedStackDataset payload to output/extracted/stackoverflow/{question_id}.json.
   *
   * @param dataset ExtractedStackDataset object
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedStackDataset): Promise<string> {
    const validated = ExtractedStackDatasetSchema.parse(dataset);
    const filename = `${validated.question.id}.json`;
    const filePath = path.join(this.outputDir, filename);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }
}
