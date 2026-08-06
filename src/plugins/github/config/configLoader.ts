import {
  CollectorConfig,
  CollectorConfigInput,
  CollectorConfigSchema,
} from './collectorConfig.js';

export class InvalidCollectorConfigError extends Error {
  constructor(message: string) {
    super(`[CollectorConfigLoader] ${message}`);
    this.name = 'InvalidCollectorConfigError';
  }
}

/**
 * CollectorConfigLoader Responsibility:
 * Parse, resolve environment variables (e.g. GITHUB_TOKEN), apply defaults,
 * and validate runtime configuration for the GitHub Collector subsystem.
 */
export class CollectorConfigLoader {
  /**
   * Loads and validates a CollectorConfig object, resolving process.env fallbacks.
   *
   * @param overrides Optional partial configuration inputs
   * @returns Fully resolved and validated CollectorConfig instance
   */
  public load(overrides: CollectorConfigInput = {}): CollectorConfig {
    const token = overrides.githubToken || process.env.GITHUB_TOKEN || undefined;

    // Auto-scale concurrency if token is present and concurrency was not explicitly set
    const concurrency = overrides.concurrency || (token ? 15 : 5);

    const mergedInput: CollectorConfigInput = {
      ...overrides,
      githubToken: token,
      concurrency,
    };

    const parseResult = CollectorConfigSchema.safeParse(mergedInput);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidCollectorConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
