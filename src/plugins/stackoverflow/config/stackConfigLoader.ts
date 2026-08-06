import {
  StackOverflowConfig,
  StackOverflowConfigInput,
  StackOverflowConfigSchema,
} from './stackConfig.js';

export class InvalidStackConfigError extends Error {
  constructor(message: string) {
    super(`[StackConfigLoader] ${message}`);
    this.name = 'InvalidStackConfigError';
  }
}

/**
 * StackConfigLoader Responsibility:
 * Parse, validate, and apply system defaults for the Stack Overflow Collector subsystem.
 */
export class StackConfigLoader {
  /**
   * Loads and validates a StackOverflowConfig configuration instance.
   *
   * @param input User configuration parameters
   * @returns Fully parsed and validated StackOverflowConfig instance
   */
  public load(input: StackOverflowConfigInput): StackOverflowConfig {
    const mergedInput = {
      ...input,
      stackExchangeKey: input.stackExchangeKey || process.env.STACK_EXCHANGE_KEY,
    };

    const parseResult = StackOverflowConfigSchema.safeParse(mergedInput);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidStackConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
