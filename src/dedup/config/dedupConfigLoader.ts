import { DedupConfig, DedupConfigInput, DedupConfigSchema } from './dedupConfig.js';

export class InvalidDedupConfigError extends Error {
  constructor(message: string) {
    super(`[DedupConfigLoader] ${message}`);
    this.name = 'InvalidDedupConfigError';
  }
}

/**
 * DedupConfigLoader Subsystem:
 * Parses, validates, and applies default configuration options for the Deduplication Engine.
 */
export class DedupConfigLoader {
  public load(input?: DedupConfigInput): DedupConfig {
    const parseResult = DedupConfigSchema.safeParse(input || {});

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidDedupConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
