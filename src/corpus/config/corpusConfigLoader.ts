import fs from 'node:fs';
import path from 'node:path';
import { CorpusConfig, CorpusConfigInput, CorpusConfigSchema } from './corpusConfig.js';

export class InvalidCorpusConfigError extends Error {
  constructor(message: string) {
    super(`[CorpusConfigLoader] ${message}`);
    this.name = 'InvalidCorpusConfigError';
  }
}

/**
 * CorpusConfigLoader Subsystem:
 * Parses, validates, and applies default options for the Generic Corpus Builder.
 */
export class CorpusConfigLoader {
  public load(input?: CorpusConfigInput): CorpusConfig {
    let fileConfig: any = {};
    try {
      const candidatePaths = [
        path.resolve('config/json/corpus.json'),
        path.resolve('config/corpus.json'),
      ];
      for (const diskPath of candidatePaths) {
        if (fs.existsSync(diskPath)) {
          const raw = fs.readFileSync(diskPath, 'utf-8');
          fileConfig = JSON.parse(raw);
          break;
        }
      }
    } catch {
      // ignore
    }

    const merged = { ...fileConfig, ...(input || {}) };
    const parseResult = CorpusConfigSchema.safeParse(merged);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidCorpusConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
