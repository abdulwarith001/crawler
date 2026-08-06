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
    const parseResult = CorpusConfigSchema.safeParse(input || {});

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidCorpusConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
