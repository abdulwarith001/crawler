import fs from 'node:fs/promises';
import path from 'node:path';
import { DevDocsExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedDevDocsDataset, ExtractedDevDocsDatasetSchema } from '../types/index.js';
import { RawDevDocsDataset, RawDevDocsDatasetSchema } from '../../../plugins/devdocs/types/index.js';

export class DevDocsExtractorStorage {
  constructor(private readonly config: DevDocsExtractorConfig) {}

  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.config.inputDir);
      return files
        .filter((f) => f.endsWith('.json'))
        .map((f) => path.join(this.config.inputDir, f));
    } catch {
      return [];
    }
  }

  public async readRawDataset(filePath: string): Promise<RawDevDocsDataset> {
    const raw = await fs.readFile(filePath, 'utf-8');
    return RawDevDocsDatasetSchema.parse(JSON.parse(raw));
  }

  public getExtractedDatasetPath(slug: string): string {
    const safeSlug = slug.replace(/[^a-zA-Z0-9._-]/g, '_');
    return path.join(this.config.outputDir, `${safeSlug}.json`);
  }

  public async saveExtractedDataset(dataset: ExtractedDevDocsDataset): Promise<string> {
    const filePath = this.getExtractedDatasetPath(dataset.slug);
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(dataset, null, 2), 'utf-8');
    return filePath;
  }

  public async isExtracted(slug: string): Promise<boolean> {
    if (this.config.overwrite) return false;
    try {
      const filePath = this.getExtractedDatasetPath(slug);
      await fs.access(filePath);
      return true;
    } catch {
      return false;
    }
  }

  public async loadExtractedDataset(slug: string): Promise<ExtractedDevDocsDataset | null> {
    try {
      const filePath = this.getExtractedDatasetPath(slug);
      const raw = await fs.readFile(filePath, 'utf-8');
      return ExtractedDevDocsDatasetSchema.parse(JSON.parse(raw));
    } catch {
      return null;
    }
  }
}
