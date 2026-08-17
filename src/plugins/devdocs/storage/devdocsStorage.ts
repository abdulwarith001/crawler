import fs from 'node:fs/promises';
import path from 'node:path';
import { DevDocsConfig } from '../config/devdocsConfig.js';
import { RawDevDocsDataset, RawDevDocsDatasetSchema } from '../types/index.js';

export class DevDocsStorage {
  constructor(private readonly config: DevDocsConfig) {}

  public getRawDatasetPath(slug: string): string {
    const safeSlug = slug.replace(/[^a-zA-Z0-9._-]/g, '_');
    return path.join(this.config.outputDir, `${safeSlug}.json`);
  }

  public async saveRawDataset(dataset: RawDevDocsDataset): Promise<string> {
    const filePath = this.getRawDatasetPath(dataset.slug);
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(dataset, null, 2), 'utf-8');
    return filePath;
  }

  public async loadRawDataset(slug: string): Promise<RawDevDocsDataset | null> {
    const filePath = this.getRawDatasetPath(slug);
    try {
      const raw = await fs.readFile(filePath, 'utf-8');
      return RawDevDocsDatasetSchema.parse(JSON.parse(raw));
    } catch {
      return null;
    }
  }

  public async isDatasetFresh(slug: string, latestMtime?: number): Promise<boolean> {
    if (this.config.forceRefresh || !latestMtime) {
      return false;
    }
    const existing = await this.loadRawDataset(slug);
    if (!existing || !existing.mtime) {
      return false;
    }
    return existing.mtime >= latestMtime;
  }

  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.config.outputDir);
      return files
        .filter((f) => f.endsWith('.json'))
        .map((f) => path.join(this.config.outputDir, f));
    } catch {
      return [];
    }
  }
}
