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
   * Loads an existing tag dataset if present on disk.
   *
   * @param tag Tag name
   * @returns RawTagDataset or null if not found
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
