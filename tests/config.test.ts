import { describe, it, expect } from 'vitest';
import { CrawlConfigSchema } from '../src/types/index.js';

describe('CrawlConfigSchema', () => {
  it('should parse valid minimal config and supply default values', () => {
    const parsed = CrawlConfigSchema.parse({
      seedUrls: ['https://example.com'],
    });

    expect(parsed).toEqual({
      seedUrls: ['https://example.com'],
      maxDepth: 5,
      maxPages: 1000,
      concurrency: 5,
      requestDelay: 500,
      sameDomainOnly: true,
      scopedPathOnly: false,
      respectRobotsTxt: false,
      saveHtml: true,
    });

  });

  it('should reject empty seedUrls array', () => {
    expect(() => CrawlConfigSchema.parse({ seedUrls: [] })).toThrow();
  });

  it('should reject invalid seed URLs', () => {
    expect(() => CrawlConfigSchema.parse({ seedUrls: ['invalid-url'] })).toThrow();
  });

  it('should allow overriding defaults', () => {
    const parsed = CrawlConfigSchema.parse({
      seedUrls: ['https://example.com'],
      maxDepth: 2,
      concurrency: 10,
      saveHtml: false,
    });

    expect(parsed.maxDepth).toBe(2);
    expect(parsed.concurrency).toBe(10);
    expect(parsed.saveHtml).toBe(false);
  });
});
