import {
  TransformerConfig,
  TransformerConfigInput,
  TransformerConfigSchema,
} from './transformerConfig.js';

export class InvalidTransformerConfigError extends Error {
  constructor(message: string) {
    super(`[TransformerConfigLoader] ${message}`);
    this.name = 'InvalidTransformerConfigError';
  }
}

/**
 * TransformerConfigLoader Subsystem:
 * Parses, validates, and applies default configuration for the Stack Overflow Transformer Engine.
 */
export class TransformerConfigLoader {
  public load(input?: TransformerConfigInput): TransformerConfig {
    const parseResult = TransformerConfigSchema.safeParse(input || {});

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidTransformerConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
