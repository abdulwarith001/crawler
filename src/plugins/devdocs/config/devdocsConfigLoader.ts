import fs from 'node:fs';
import path from 'node:path';
import { DevDocsConfig, DevDocsConfigInput, DevDocsConfigSchema } from './devdocsConfig.js';

export class DevDocsConfigLoader {
  private readonly configPath: string;

  constructor(customPath?: string) {
    const defaultPath = 'config/json/devdocs.json';
    const chosen = customPath || defaultPath;
    const resolved = path.resolve(process.cwd(), chosen);
    if (!fs.existsSync(resolved)) {
      const alt = chosen.includes('config/json/')
        ? chosen.replace('config/json/', 'config/')
        : chosen.replace('config/', 'config/json/');
      const resolvedAlt = path.resolve(process.cwd(), alt);
      if (fs.existsSync(resolvedAlt)) {
        this.configPath = resolvedAlt;
        return;
      }
    }
    this.configPath = resolved;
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
