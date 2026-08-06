/**
 * WikiUrlNormalizer Subsystem:
 * Normalizes seed topics, relative paths, and full Wikipedia URLs into canonical article URLs.
 */
export class WikiUrlNormalizer {
  private readonly baseUrl = 'https://en.wikipedia.org';

  /**
   * Normalizes a topic string, relative URL, or full Wikipedia URL into a canonical Wikipedia URL.
   *
   * @param input Topic string (e.g. "Artificial intelligence") or relative/absolute URL
   * @returns Canonical Wikipedia URL string or null if invalid
   */
  public normalize(input: string): string | null {
    if (!input || typeof input !== 'string') return null;

    let target = input.trim();

    // Handle raw topic strings (e.g. "Artificial intelligence", "Transformer (deep learning)")
    if (!target.startsWith('http://') && !target.startsWith('https://') && !target.startsWith('/')) {
      const slug = encodeURI(target.replace(/\s+/g, '_'));
      return `${this.baseUrl}/wiki/${slug}`;
    }

    // Handle relative paths (e.g. "/wiki/Machine_learning")
    if (target.startsWith('/')) {
      target = `${this.baseUrl}${target}`;
    }

    try {
      const u = new URL(target);
      // Strip anchor hash fragments (e.g. #See_also, #References)
      u.hash = '';

      // Must be a wikipedia.org host
      if (!u.hostname.includes('wikipedia.org')) {
        return null;
      }

      return u.toString();
    } catch {
      return null;
    }
  }

  /**
   * Extracts a human-readable article title from a canonical Wikipedia URL.
   *
   * @param url Canonical Wikipedia URL string
   * @returns Title string (e.g. "Artificial intelligence")
   */
  public extractTitle(url: string): string {
    try {
      const u = new URL(url);
      const rawSlug = u.pathname.replace('/wiki/', '');
      return decodeURIComponent(rawSlug).replace(/_/g, ' ');
    } catch {
      return url;
    }
  }
}
