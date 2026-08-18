import fs from 'node:fs';
import path from 'node:path';
import { CpConfig, CpConfigInput, CpConfigSchema } from './cpConfig.js';

export class CpConfigLoader {
  private readonly configPath: string;

  constructor(customPath = 'config/cp.json') {
    this.configPath = path.resolve(process.cwd(), customPath);
  }

  public load(overrideInput?: Partial<CpConfigInput>): CpConfig {
    let fileConfig: Record<string, any> = {};

    if (fs.existsSync(this.configPath)) {
      try {
        const raw = fs.readFileSync(this.configPath, 'utf-8');
        fileConfig = JSON.parse(raw);
      } catch (err: any) {
        throw new Error(`Failed to parse CP config at "${this.configPath}": ${err?.message}`);
      }
    }

    const merged = {
      ...fileConfig,
      ...(overrideInput || {}),
    };

    return CpConfigSchema.parse(merged);
  }
}
