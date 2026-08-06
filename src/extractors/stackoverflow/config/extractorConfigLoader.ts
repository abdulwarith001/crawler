import {
  ExtractorConfig,
  ExtractorConfigInput,
  ExtractorConfigSchema,
} from './extractorConfig.js';

export class InvalidExtractorConfigError extends Error {
  constructor(message: string) {
    super(`[ExtractorConfigLoader] ${message}`);
    this.name = 'InvalidExtractorConfigError';
  }
}

/**
 * ExtractorConfigLoader Subsystem:
 * Parses, validates, and applies default configuration for the Stack Overflow Extraction Engine.
 */
export class ExtractorConfigLoader {
  public load(input?: ExtractorConfigInput): ExtractorConfig {
    const parseResult = ExtractorConfigSchema.safeParse(input || {});

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidExtractorConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
