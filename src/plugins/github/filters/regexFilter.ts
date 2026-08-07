import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * RegexFilter Responsibility:
 * Rejects files whose paths match any of the configured exclusion regex patterns.
 */
export class RegexFilter implements FileFilter {
  readonly name = 'RegexFilter';
  private readonly patterns: RegExp[];

  constructor(excludedRegex: string[]) {
    this.patterns = excludedRegex.map((pattern) => {
      try {
        return new RegExp(pattern);
      } catch {
        console.warn(`[RegexFilter Warning] Invalid regex pattern: "${pattern}" — skipping.`);
        return null;
      }
    }).filter((r): r is RegExp => r !== null);
  }

  shouldKeep(item: FileFilterItem): FilterResult {
    const normalizedPath = item.path.replace(/\\/g, '/');

    for (const regex of this.patterns) {
      if (regex.test(normalizedPath)) {
        return {
          allowed: false,
          reason: `Matched excluded regex pattern: ${regex.source}`,
        };
      }
    }

    return { allowed: true };
  }
}
