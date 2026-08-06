/**
 * UrlNormalizer Responsibility:
 * Resolves relative URLs against a base URL, strips hash fragments (#),
 * and normalizes trailing slashes.
 */
export class UrlNormalizer {
  /**
   * Normalizes a raw URL string against a base URL.
   *
   * @param rawUrl Raw URL or path string (e.g. "/docs/learn#section")
   * @param baseUrl Base context URL string
   * @returns Normalized URL string or null if invalid
   */
  public normalize(rawUrl: string, baseUrl?: string): string | null {
    if (!rawUrl || typeof rawUrl !== 'string') return null;

    const trimmed = rawUrl.trim();
    if (trimmed.startsWith('javascript:') || trimmed.startsWith('mailto:') || trimmed.startsWith('tel:')) {
      return null;
    }

    try {
      const parsed = baseUrl ? new URL(trimmed, baseUrl) : new URL(trimmed);

      // Strip hash fragment
      parsed.hash = '';

      // Normalize pathname trailing slash (collapse multiple slashes)
      parsed.pathname = parsed.pathname.replace(/\/+/g, '/');

      // Keep root slash if pathname is empty
      if (!parsed.pathname) {
        parsed.pathname = '/';
      }

      return parsed.toString();
    } catch {
      return null;
    }
  }
}
