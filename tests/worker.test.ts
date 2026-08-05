import { describe, it, expect, vi, beforeEach } from 'vitest';
import { Worker } from '../src/crawler/worker.js';
import { IFetcher } from '../src/network/fetcher.js';
import { RateLimiter } from '../src/network/rateLimiter.js';
import { IRobotsParser } from '../src/network/robots.js';
import { IStorage } from '../src/storage/storage.js';
import { QueueItem, CrawledPage } from '../src/types/index.js';

describe('Worker', () => {
  let mockFetcher: IFetcher;
  let mockRateLimiter: RateLimiter;
  let mockRobotsParser: IRobotsParser;
  let mockStorage: IStorage;

  beforeEach(() => {
    mockFetcher = { fetch: vi.fn() };
    mockRateLimiter = { throttle: vi.fn().mockResolvedValue(undefined) } as unknown as RateLimiter;
    mockRobotsParser = { isAllowed: vi.fn().mockResolvedValue(true) };
    mockStorage = { savePage: vi.fn().mockResolvedValue(undefined), saveMany: vi.fn(), finish: vi.fn() };
  });

  it('should process item successfully, extract links, and save to storage', async () => {
    const html = `
      <html>
        <head><title>Test Page</title></head>
        <body><a href="/link1">Link 1</a></body>
      </html>
    `;

    vi.mocked(mockFetcher.fetch).mockResolvedValueOnce({
      url: 'https://example.com/',
      status: 200,
      headers: { 'content-type': 'text/html' },
      html,
    });

    const worker = new Worker({
      fetcher: mockFetcher,
      rateLimiter: mockRateLimiter,
      robotsParser: mockRobotsParser,
      storage: mockStorage,
      respectRobotsTxt: true,
    });

    const queueItem: QueueItem = { url: 'https://example.com/', depth: 0, parent: null };
    const result = await worker.processItem(queueItem);

    expect(result.status).toBe(200);
    expect(result.extractedLinks).toEqual(['https://example.com/link1']);
    expect(mockStorage.savePage).toHaveBeenCalledTimes(1);

    const savedPage = vi.mocked(mockStorage.savePage).mock.calls[0][0] as CrawledPage;
    expect(savedPage.title).toBe('Test Page');
    expect(savedPage.depth).toBe(0);
  });

  it('should skip item if blocked by robots.txt', async () => {
    vi.mocked(mockRobotsParser.isAllowed).mockResolvedValueOnce(false);

    const worker = new Worker({
      fetcher: mockFetcher,
      rateLimiter: mockRateLimiter,
      robotsParser: mockRobotsParser,
      storage: mockStorage,
      respectRobotsTxt: true,
    });

    const result = await worker.processItem({ url: 'https://example.com/secret', depth: 1, parent: 'https://example.com/' });

    expect(result.skipped).toBe(true);
    expect(result.status).toBe(403);
    expect(mockFetcher.fetch).not.toHaveBeenCalled();
    expect(mockStorage.savePage).not.toHaveBeenCalled();
  });
});
