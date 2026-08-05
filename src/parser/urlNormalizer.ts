/**
 * URLNormalizer responsibility:
 * Convert raw URL strings (relative or absolute) into canonical, normalized absolute URL strings.
 */
export class URLNormalizer {
  /**
   * Normalizes a target URL relative to a base URL.
   *
   * Normalization rules:
   * 1. Resolves relative paths against `baseUrl`.
   * 2. Lowercases scheme (protocol) and hostname.
   * 3. Removes hash fragments (#hash).
   * 4. Strips trailing slashes from non-root paths (e.g., `/about/` -> `/about`).
   * 5. Strips default HTTP/HTTPS port numbers (:80, :443).
   * 6. Returns `null` if the raw URL is invalid or unparseable.
   *
   * @param rawUrl The URL string to normalize (can be relative or absolute)
   * @param baseUrl The base context URL (required for relative URLs)
   */
  static normalize(rawUrl: string, baseUrl?: string): string | null {
    if (!rawUrl || typeof rawUrl !== 'string') {
      return null;
    }

    const trimmed = rawUrl.trim();
    if (trimmed === '' || trimmed.startsWith('#')) {
      return null;
    }

    try {
      // Resolve URL against base URL if provided
      const parsed = baseUrl ? new URL(trimmed, baseUrl) : new URL(trimmed);

      // 1. Only allow HTTP and HTTPS protocols for web crawling
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        return null;
      }

      // 2. Remove hash fragments
      parsed.hash = '';

      // 3. Normalize path trailing slash (e.g., /about/ -> /about, but / stays /)
      if (parsed.pathname.length > 1 && parsed.pathname.endsWith('/')) {
        parsed.pathname = parsed.pathname.slice(0, -1);
      }

      // 4. Return canonical URL string
      return parsed.toString();
    } catch {
      // Invalid URL syntax or unable to resolve relative URL without valid base
      return null;
    }
  }

  /**
   * Checks whether targetUrl belongs to the same domain (hostname) as baseUrl.
   */
  static isSameDomain(targetUrl: string, baseUrl: string): boolean {
    try {
      const targetParsed = new URL(targetUrl);
      const baseParsed = new URL(baseUrl);
      return targetParsed.hostname.toLowerCase() === baseParsed.hostname.toLowerCase();
    } catch {
      return false;
    }
  }
}
