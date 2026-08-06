import { UrlFilter, UrlFilterResult } from './interfaces.js';

/**
 * SearchFilter Responsibility:
 * Rejects utility, search forms, authentication portals, and version selector URLs.
 */
export class SearchFilter implements UrlFilter {
  readonly name = 'SearchFilter';
  private readonly ignoredPaths: string[];

  constructor(ignoredPaths: string[]) {
    this.ignoredPaths = ignoredPaths.map((p) => p.toLowerCase());
  }

  shouldKeep(url: string): UrlFilterResult {
    try {
      const parsed = new URL(url);
      const pathname = parsed.pathname.toLowerCase();
      const search = parsed.search.toLowerCase();

      // Check query params for search terms (e.g. ?q=, ?s=, ?search=)
      if (search.includes('?q=') || search.includes('&q=') || search.includes('?s=') || search.includes('&s=') || search.includes('search=')) {
        return { allowed: false, reason: 'URL contains search query parameters' };
      }

      // Check path segments against ignored paths
      for (const ignoredPath of this.ignoredPaths) {
        if (pathname.includes(ignoredPath)) {
          return {
            allowed: false,
            reason: `URL contains ignored utility path segment "${ignoredPath}"`,
          };
        }
      }

      return { allowed: true };
    } catch {
      return { allowed: false, reason: 'Invalid URL string for search check' };
    }
  }
}
