import fs from 'node:fs';
import path from 'node:path';
import { WikiDumpConfig, WikiDumpConfigInput, WikiDumpConfigSchema } from './wikiDumpConfig.js';

export class WikiDumpConfigLoader {
  private readonly configPath: string;

  constructor(customPath = 'config/wikipedia_dump.json') {
    this.configPath = path.resolve(process.cwd(), customPath);
  }

  public load(overrideInput?: Partial<WikiDumpConfigInput>): WikiDumpConfig {
    let fileConfig: Record<string, any> = {};

    if (fs.existsSync(this.configPath)) {
      try {
        const rawContent = fs.readFileSync(this.configPath, 'utf-8');
        fileConfig = JSON.parse(rawContent);
      } catch (err: any) {
        throw new Error(`Failed to parse Wikipedia dump config at "${this.configPath}": ${err?.message}`);
      }
    }

    const merged = {
      ...fileConfig,
      ...(overrideInput || {}),
    };

    return WikiDumpConfigSchema.parse(merged);
  }
}
