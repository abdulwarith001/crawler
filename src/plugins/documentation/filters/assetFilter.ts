import { UrlFilter, UrlFilterResult } from './interfaces.js';

/**
 * AssetFilter Responsibility:
 * Rejects URLs pointing to non-HTML binary media, fonts, documents, or script bundles.
 */
export class AssetFilter implements UrlFilter {
  readonly name = 'AssetFilter';
  private readonly ignoredSet: Set<string>;

  constructor(ignoredExtensions: string[]) {
    this.ignoredSet = new Set(ignoredExtensions.map((ext) => ext.toLowerCase().replace(/^\./, '')));
  }

  shouldKeep(url: string): UrlFilterResult {
    try {
      const parsed = new URL(url);
      const pathname = parsed.pathname.toLowerCase();

      const lastDotIndex = pathname.lastIndexOf('.');
      if (lastDotIndex === -1 || lastDotIndex === pathname.length - 1) {
        return { allowed: true };
      }

      const ext = pathname.slice(lastDotIndex + 1);
      if (this.ignoredSet.has(ext)) {
        return {
          allowed: false,
          reason: `Ignored asset file extension: ".${ext}"`,
        };
      }

      return { allowed: true };
    } catch {
      return { allowed: false, reason: 'Invalid URL string' };
    }
  }
}
