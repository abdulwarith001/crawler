import { describe, it, expect, vi, beforeEach } from 'vitest';
import { RateLimiter } from '../src/network/rateLimiter.js';
import { RobotsParser } from '../src/network/robots.js';
import { IFetcher } from '../src/network/fetcher.js';

describe('RateLimiter', () => {
  it('should enforce delay between back-to-back requests to the same domain', async () => {
    const minDelay = 100;
    const rateLimiter = new RateLimiter(minDelay);

    const url1 = 'https://example.com/page1';
    const url2 = 'https://example.com/page2';

    const startTime = Date.now();
    await rateLimiter.throttle(url1);
    await rateLimiter.throttle(url2);
    const totalElapsed = Date.now() - startTime;

    expect(totalElapsed).toBeGreaterThanOrEqual(minDelay - 15); // Allow slight timer variance
  });

  it('should not delay requests to different domains', async () => {
    const rateLimiter = new RateLimiter(500);

    const startTime = Date.now();
    await rateLimiter.throttle('https://domainA.com/page');
    await rateLimiter.throttle('https://domainB.com/page');
    const elapsed = Date.now() - startTime;

    expect(elapsed).toBeLessThan(200);
  });
});

describe('RobotsParser', () => {
  let mockFetcher: IFetcher;

  beforeEach(() => {
    mockFetcher = {
      fetch: vi.fn(),
    };
  });

  it('should allow crawling if robots.txt returns 404', async () => {
    vi.mocked(mockFetcher.fetch).mockResolvedValueOnce({
      url: 'https://example.com/robots.txt',
      status: 404,
      headers: {},
      html: null,
      error: 'Not found',
    });

    const parser = new RobotsParser(mockFetcher);

    expect(await parser.isAllowed('https://example.com/admin')).toBe(true);
    expect(await parser.isAllowed('https://example.com/public')).toBe(true);
  });

  it('should block disallowed paths based on robots.txt content', async () => {
    const robotsContent = `
      User-agent: *
      Disallow: /admin
      Disallow: /private/
      Allow: /admin/public
    `;

    vi.mocked(mockFetcher.fetch).mockResolvedValueOnce({
      url: 'https://example.com/robots.txt',
      status: 200,
      headers: {},
      html: robotsContent,
    });

    const parser = new RobotsParser(mockFetcher);

    expect(await parser.isAllowed('https://example.com/admin/dashboard')).toBe(false);
    expect(await parser.isAllowed('https://example.com/private/data')).toBe(false);
    expect(await parser.isAllowed('https://example.com/admin/public')).toBe(true); // Allow override
    expect(await parser.isAllowed('https://example.com/blog')).toBe(true);
  });

  it('should cache robots.txt per origin and only fetch once', async () => {
    vi.mocked(mockFetcher.fetch).mockResolvedValueOnce({
      url: 'https://example.com/robots.txt',
      status: 200,
      headers: {},
      html: 'User-agent: *\nDisallow: /secret',
    });

    const parser = new RobotsParser(mockFetcher);

    await parser.isAllowed('https://example.com/page1');
    await parser.isAllowed('https://example.com/page2');
    await parser.isAllowed('https://example.com/secret');

    expect(mockFetcher.fetch).toHaveBeenCalledTimes(1);
  });
});
