import fs from 'node:fs/promises';
import path from 'node:path';
import { RawCpDataset, RawCpDatasetSchema } from '../types/index.js';

export class CpStorage {
  constructor(private readonly outputDir: string) {}

  public async init(): Promise<void> {
    await fs.mkdir(this.outputDir, { recursive: true });
  }

  public async saveDataset(filename: string, dataset: RawCpDataset): Promise<string> {
    await this.init();
    const filePath = path.join(this.outputDir, filename);
    const validated = RawCpDatasetSchema.parse(dataset);
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');
    return filePath;
  }
}
