import fs from 'node:fs';
import path from 'node:path';
import { DedupConfig, DedupConfigInput, DedupConfigSchema } from './dedupConfig.js';

export class InvalidDedupConfigError extends Error {
  constructor(message: string) {
    super(`[DedupConfigLoader] ${message}`);
    this.name = 'InvalidDedupConfigError';
  }
}

/**
 * DedupConfigLoader Subsystem:
 * Parses, validates, and applies configuration options from config/dedup.json and overrides.
 */
export class DedupConfigLoader {
  private readonly configPath: string;

  constructor(customPath?: string) {
    const defaultPath = 'config/json/dedup.json';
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

  public load(input?: DedupConfigInput): DedupConfig {
    let fileConfig: Record<string, any> = {};

    if (fs.existsSync(this.configPath)) {
      try {
        const rawContent = fs.readFileSync(this.configPath, 'utf-8');
        fileConfig = JSON.parse(rawContent);
      } catch (err: any) {
        throw new InvalidDedupConfigError(`Failed to parse dedup config at "${this.configPath}": ${err?.message}`);
      }
    }

    const merged = {
      ...fileConfig,
      ...(input || {}),
    };

    const parseResult = DedupConfigSchema.safeParse(merged);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidDedupConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
