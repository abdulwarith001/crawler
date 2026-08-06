import {
  DocCrawlConfig,
  DocCrawlConfigInput,
  DocCrawlConfigSchema,
} from './docConfig.js';

export class InvalidDocConfigError extends Error {
  constructor(message: string) {
    super(`[DocConfigLoader] ${message}`);
    this.name = 'InvalidDocConfigError';
  }
}

/**
 * DocConfigLoader Responsibility:
 * Parse, apply system defaults, and validate runtime options for the Documentation Collector.
 */
export class DocConfigLoader {
  /**
   * Loads and validates a DocCrawlConfig configuration instance.
   *
   * @param input Raw user options (must include seedUrl)
   * @returns Fully resolved and validated DocCrawlConfig instance
   */
  public load(input: DocCrawlConfigInput): DocCrawlConfig {
    let scopedPathOnly = input.scopedPathOnly;

    if (scopedPathOnly === undefined && input.seedUrl) {
      try {
        const u = new URL(input.seedUrl);
        const cleanPath = u.pathname.replace(/\/$/, '');
        if (cleanPath.length > 1) {
          scopedPathOnly = true;
        }
      } catch {
        // ignore url parse error, Zod will catch it
      }
    }

    const mergedInput = {
      ...input,
      scopedPathOnly: scopedPathOnly ?? false,
    };

    const parseResult = DocCrawlConfigSchema.safeParse(mergedInput);

    if (!parseResult.success) {
      const issue = parseResult.error.issues[0]?.message || 'Configuration validation failed';
      throw new InvalidDocConfigError(`Invalid configuration: ${issue}`);
    }

    return parseResult.data;
  }
}
