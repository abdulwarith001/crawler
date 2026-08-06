import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedRepoDataset, ExtractedRepoDatasetSchema } from '../types/index.js';

/**
 * GitHubExtractorStorage Subsystem:
 * Manages scanning raw GitHub datasets from output/github/ and saving validated extracted JSON
 * records to output/extracted/github/{owner}_{repo}.json.
 */
export class GitHubExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw repository JSON files.
   *
   * @returns Array of relative filenames (e.g. ["facebook_react.json"])
   */
  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json'));
    } catch {
      return [];
    }
  }

  /**
   * Reads raw repository JSON dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch {
      return null;
    }
  }

  /**
   * Validates and exports ExtractedRepoDataset payload to output/extracted/github/{owner}_{repo}.json.
   *
   * @param dataset ExtractedRepoDataset object
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedRepoDataset): Promise<string> {
    const validated = ExtractedRepoDatasetSchema.parse(dataset);
    const slug = `${validated.repository.owner}_${validated.repository.repo}`.toLowerCase();
    const filePath = path.join(this.outputDir, `${slug}.json`);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }
}
