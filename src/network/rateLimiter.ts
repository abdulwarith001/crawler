/**
 * RateLimiter responsibility:
 * Enforces per-domain request throttling to ensure polite crawling behavior.
 * Ensures at least `minDelayMs` milliseconds elapse between consecutive requests to the same hostname.
 */
export class RateLimiter {
  private lastRequestMap = new Map<string, number>();

  constructor(private minDelayMs: number = 500) {}

  /**
   * Delays execution if the minimum delay threshold has not passed for the given URL's domain.
   *
   * @param url Target URL to be requested
   */
  async throttle(url: string): Promise<void> {
    if (this.minDelayMs <= 0) {
      return;
    }

    try {
      const hostname = new URL(url).hostname.toLowerCase();
      const lastTime = this.lastRequestMap.get(hostname) ?? 0;
      const now = Date.now();
      const elapsed = now - lastTime;

      if (elapsed < this.minDelayMs) {
        const waitMs = this.minDelayMs - elapsed;
        await this.sleep(waitMs);
      }

      // Record timestamp of this outbound request
      this.lastRequestMap.set(hostname, Date.now());
    } catch {
      // Ignore if URL is unparseable
    }
  }

  private sleep(ms: number): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }
}
