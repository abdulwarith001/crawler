import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractedCpDataset, ExtractedCpDatasetSchema } from '../types/index.js';

export class CpExtractorStorage {
  constructor(private readonly outputDir: string) {}

  public async init(): Promise<void> {
    await fs.mkdir(this.outputDir, { recursive: true });
  }

  public async saveExtractedDataset(filename: string, dataset: ExtractedCpDataset): Promise<string> {
    await this.init();
    const filePath = path.join(this.outputDir, filename);
    const validated = ExtractedCpDatasetSchema.parse(dataset);
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');
    return filePath;
  }
}
