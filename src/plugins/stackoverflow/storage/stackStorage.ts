import fs from 'node:fs/promises';
import path from 'node:path';
import { StackOverflowConfig } from '../config/stackConfig.js';
import { RawTagDataset, RawTagDatasetSchema } from '../types/index.js';

/**
 * StackStorage Subsystem:
 * Manages raw JSON dataset exports for Stack Overflow tags at output/stackoverflow/{tag}.json.
 */
export class StackStorage {
  private readonly outputDir: string;

  constructor(config: StackOverflowConfig) {
    this.outputDir = config.outputDir;
  }

  /**
   * Sanitizes tag name for filesystem pathing (e.g. "reactjs", "node.js").
   */
  public getTagSlug(tag: string): string {
    return tag.toLowerCase().trim();
  }

  /**
   * Generates target file path for tag dataset export.
   */
  public getFilePath(tag: string): string {
    const slug = this.getTagSlug(tag);
    return path.join(this.outputDir, `${slug}.json`);
  }

  /**
   * Validates and persists a RawTagDataset to disk.
   *
   * @param dataset RawTagDataset object
   * @returns Absolute or relative file path written
   */
  public async saveDataset(dataset: RawTagDataset): Promise<string> {
    const validated = RawTagDatasetSchema.parse(dataset);
    const filePath = this.getFilePath(validated.tag);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }

  /**
   * Appends fetched questions incrementally to disk as JSON Lines (.jsonl).
   */
  public async appendQuestions(tag: string, questions: any[]): Promise<void> {
    if (questions.length === 0) return;
    await fs.mkdir(this.outputDir, { recursive: true });
    const slug = this.getTagSlug(tag);
    const filePath = path.join(this.outputDir, `${slug}.jsonl`);
    const lines = questions.map((q) => JSON.stringify(q)).join('\n') + '\n';
    await fs.appendFile(filePath, lines, 'utf-8');
  }

  /**
   * Finalizes a streamed tag dataset into a structured JSON file.
   */
  public async saveStreamedDataset(tag: string, questions: any[]): Promise<string> {
    const slug = this.getTagSlug(tag);
    const jsonlPath = path.join(this.outputDir, `${slug}.jsonl`);

    let allQuestions = questions;
    try {
      const content = await fs.readFile(jsonlPath, 'utf-8');
      const jsonlQuestions = content
        .split('\n')
        .filter((line) => line.trim().length > 0)
        .map((line) => JSON.parse(line));
      allQuestions = jsonlQuestions;
    } catch {
      // Fallback to in-memory questions if .jsonl doesn't exist
    }

    const dataset: RawTagDataset = {
      tag,
      totalQuestions: allQuestions.length,
      collectedAt: new Date().toISOString(),
      questions: allQuestions,
    };

    const targetPath = await this.saveDataset(dataset);
    try {
      await fs.unlink(jsonlPath);
    } catch {}

    return targetPath;
  }

  /**
   * Loads an existing tag dataset if present on disk.
   */
  public async loadDataset(tag: string): Promise<RawTagDataset | null> {
    const filePath = this.getFilePath(tag);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      const raw = JSON.parse(content);
      return RawTagDatasetSchema.parse(raw);
    } catch {
      return null;
    }
  }
}
