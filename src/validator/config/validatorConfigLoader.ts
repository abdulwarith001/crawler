import {
  ValidatorConfig,
  ValidatorConfigInput,
  ValidatorConfigSchema,
} from './validatorConfig.js';

export class InvalidValidatorConfigError extends Error {
  constructor(message: string) {
    super(`[ValidatorConfigLoader] ${message}`);
    this.name = 'InvalidValidatorConfigError';
  }
}

/**
 * ValidatorConfigLoader Subsystem:
 * Parses, validates, and applies default configuration options for the Universal Validator.
 */
export class ValidatorConfigLoader {
  public load(input?: ValidatorConfigInput): ValidatorConfig {
    const parseResult = ValidatorConfigSchema.safeParse(input || {});

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidValidatorConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
