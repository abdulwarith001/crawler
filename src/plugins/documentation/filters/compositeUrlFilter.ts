import { UrlFilter, UrlFilterResult } from './interfaces.js';
import { UrlNormalizer } from './urlNormalizer.js';
import { AssetFilter } from './assetFilter.js';
import { ScopeFilter } from './scopeFilter.js';
import { SearchFilter } from './searchFilter.js';
import { LanguageFilter } from './languageFilter.js';
import { DocCrawlConfig } from '../config/docConfig.js';

export interface FilteredUrlResult {
  normalizedUrl: string | null;
  allowed: boolean;
  reason?: string;
}

export interface DocFilterStats {
  acceptedCount: number;
  skippedCount: number;
  skipReasons: Record<string, number>;
}

/**
 * CompositeUrlFilter Responsibility:
 * Orchestrates normalization and all URL strategy filters, keeping metrics on accepted vs skipped URLs.
 */
export class CompositeUrlFilter {
  private readonly normalizer: UrlNormalizer;
  private readonly filters: UrlFilter[];

  private stats: DocFilterStats = {
    acceptedCount: 0,
    skippedCount: 0,
    skipReasons: {},
  };

  constructor(config: DocCrawlConfig) {
    this.normalizer = new UrlNormalizer();
    this.filters = [
      new ScopeFilter(config.sameDomainOnly, config.scopedPathOnly),
      new AssetFilter(config.ignoredExtensions),
      new SearchFilter(config.ignoredPaths),
      new LanguageFilter(),
    ];
  }

  /**
   * Normalizes and evaluates whether a URL should be queued/crawled.
   *
   * @param rawUrl Raw URL or relative path
   * @param baseUrl Base context URL
   * @returns FilteredUrlResult
   */
  public normalizeAndFilter(rawUrl: string, baseUrl: string): FilteredUrlResult {
    const normalizedUrl = this.normalizer.normalize(rawUrl, baseUrl);

    if (!normalizedUrl) {
      this.recordSkip('Invalid or unparseable URL');
      return { normalizedUrl: null, allowed: false, reason: 'Invalid or unparseable URL' };
    }

    for (const filter of this.filters) {
      const result = filter.shouldKeep(normalizedUrl, baseUrl);
      if (!result.allowed) {
        this.recordSkip(result.reason || 'Filtered out');
        return { normalizedUrl, allowed: false, reason: result.reason };
      }
    }

    this.stats.acceptedCount++;
    return { normalizedUrl, allowed: true };
  }

  public getStats(): DocFilterStats {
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
