import {
  WikiCrawlConfig,
  WikiCrawlConfigInput,
  WikiCrawlConfigSchema,
} from './wikiConfig.js';

export class InvalidWikiConfigError extends Error {
  constructor(message: string) {
    super(`[WikiConfigLoader] ${message}`);
    this.name = 'InvalidWikiConfigError';
  }
}

/**
 * WikiConfigLoader Responsibility:
 * Parse, validate, and apply system defaults for the Wikipedia Collector subsystem.
 */
export class WikiConfigLoader {
  /**
   * Loads and validates a WikiCrawlConfig configuration instance.
   *
   * @param input Raw user options
   * @returns Fully parsed and validated WikiCrawlConfig instance
   */
  public load(input: WikiCrawlConfigInput): WikiCrawlConfig {
    const parseResult = WikiCrawlConfigSchema.safeParse(input);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidWikiConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
