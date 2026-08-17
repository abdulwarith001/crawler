import fs from 'node:fs';
import path from 'node:path';
import { DevDocsConfig, DevDocsConfigInput, DevDocsConfigSchema } from './devdocsConfig.js';

export class DevDocsConfigLoader {
  private readonly configPath: string;

  constructor(customPath = 'config/devdocs.json') {
    this.configPath = path.resolve(process.cwd(), customPath);
  }

  public load(overrideInput?: Partial<DevDocsConfigInput>): DevDocsConfig {
    let fileConfig: Record<string, any> = {};

    if (fs.existsSync(this.configPath)) {
      try {
        const rawContent = fs.readFileSync(this.configPath, 'utf-8');
        fileConfig = JSON.parse(rawContent);
      } catch (err: any) {
        throw new Error(`Failed to parse DevDocs config file at "${this.configPath}": ${err?.message}`);
      }
    }

    const merged = {
      ...fileConfig,
      ...(overrideInput || {}),
    };

    return DevDocsConfigSchema.parse(merged);
  }
}
