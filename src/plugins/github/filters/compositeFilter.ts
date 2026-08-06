import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';
import { DirectoryFilter } from './directoryFilter.js';
import { ExtensionFilter } from './extensionFilter.js';
import { SizeFilter } from './sizeFilter.js';
import { LanguageDetector } from './languageDetector.js';
import { CollectorConfig } from '../config/collectorConfig.js';

export interface FilterStats {
  acceptedCount: number;
  skippedCount: number;
  skipReasons: Record<string, number>;
}

/**
 * CompositeFileFilter Responsibility:
 * Orchestrates all individual FileFilter strategies and keeps detailed filtering statistics.
 */
export class CompositeFileFilter implements FileFilter {
  readonly name = 'CompositeFileFilter';
  private readonly filters: FileFilter[];
  private readonly languageDetector: LanguageDetector;
  private readonly allowedLanguagesSet?: Set<string>;

  private stats: FilterStats = {
    acceptedCount: 0,
    skippedCount: 0,
    skipReasons: {},
  };

  constructor(config: CollectorConfig) {
    this.filters = [
      new DirectoryFilter(config.ignoredDirectories),
      new ExtensionFilter(config.ignoredExtensions),
      new SizeFilter(config.maxFileSizeBytes),
    ];
    this.languageDetector = new LanguageDetector();
    if (config.allowedLanguages && config.allowedLanguages.length > 0) {
      this.allowedLanguagesSet = new Set(config.allowedLanguages.map((l) => l.toLowerCase()));
    }
  }

  public shouldKeep(item: FileFilterItem): FilterResult {
    // 1. Run all structural and size filters
    for (const filter of this.filters) {
      const result = filter.shouldKeep(item);
      if (!result.allowed) {
        this.recordSkip(result.reason || 'Filtered out');
        return result;
      }
    }

    // 2. Check language support if explicitly restricted
    if (this.allowedLanguagesSet) {
      const lang = this.languageDetector.detectLanguage(item.path);
      if (lang === 'Unknown' || !this.allowedLanguagesSet.has(lang.toLowerCase())) {
        const reason = `Language "${lang}" is not in allowed languages list`;
        this.recordSkip(reason);
        return { allowed: false, reason };
      }
    }

    this.stats.acceptedCount++;
    return { allowed: true };
  }

  public detectLanguage(path: string): string {
    return this.languageDetector.detectLanguage(path);
  }

  public getStats(): FilterStats {
    return { ...this.stats };
  }

  public resetStats(): void {
    this.stats = {
      acceptedCount: 0,
      skippedCount: 0,
      skipReasons: {},
    };
  }

  private recordSkip(reason: string): void {
    this.stats.skippedCount++;
    this.stats.skipReasons[reason] = (this.stats.skipReasons[reason] || 0) + 1;
  }
}
