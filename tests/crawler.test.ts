import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { WebCrawler } from '../src/crawler/crawler.js';
import { IFetcher } from '../src/network/fetcher.js';
import { JsonStorage } from '../src/storage/jsonStorage.js';

describe('WebCrawler Engine', () => {
  const testOutputDir = path.join(process.cwd(), 'tests', 'crawler_out_tmp');
  const testOutputFile = path.join(testOutputDir, 'crawl.json');

  let mockFetcher: IFetcher;

  beforeEach(() => {
    mockFetcher = { fetch: vi.fn() };
  });

  afterEach(async () => {
    try {
      await fs.rm(testOutputDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should recursively crawl seed URLs, respect depth, deduplicate links, and isolate domains', async () => {
    const pages: Record<string, string> = {
      'https://example.com/': `
        <html><head><title>Home</title></head>
        <body>
          <a href="/about">About</a>
          <a href="/contact">Contact</a>
          <a href="https://external.com/ad">External Ad</a>
        </body></html>
      `,

      'https://example.com/about': `
        <html><head><title>About Us</title></head>
        <body>
          <a href="/team">Team</a>
          <a href="/">Home Again</a>
        </body></html>
      `,
      'https://example.com/contact': `
        <html><head><title>Contact Us</title></head>
        <body><a href="/">Home</a></body></html>
      `,
      'https://example.com/team': `
        <html><head><title>Our Team</title></head>
        <body><a href="/about">About</a></body></html>
      `,
    };

    vi.mocked(mockFetcher.fetch).mockImplementation(async (url: string) => {
      const html = pages[url] || null;
      return {
        url,
        status: html ? 200 : 404,
        headers: { 'content-type': 'text/html' },
        html,
      };
    });

    const storage = new JsonStorage({ outputPath: testOutputFile, saveHtml: true });

    const crawler = new WebCrawler(
      {
        seedUrls: ['https://example.com'],
        maxDepth: 2,
        maxPages: 10,
        concurrency: 2,
        requestDelay: 0,
        sameDomainOnly: true,
        respectRobotsTxt: false,
        saveHtml: true,
      },
      { fetcher: mockFetcher, storage }
    );

    const results = await crawler.crawl();

    expect(results.length).toBe(4);
    const urls = results.map((r) => r.url);
    expect(urls).toContain('https://example.com/');
    expect(urls).toContain('https://example.com/about');
    expect(urls).toContain('https://example.com/contact');
    expect(urls).toContain('https://example.com/team');
    expect(urls).not.toContain('https://external.com/ad'); // sameDomainOnly filtered external link!

    // Verify output JSON file created on disk
    const fileExists = await fs.stat(testOutputFile).then(() => true).catch(() => false);
    expect(fileExists).toBe(true);
  });

  it('should respect maxPages limit and halt crawling', async () => {
    vi.mocked(mockFetcher.fetch).mockImplementation(async (url: string) => {
      const pageNum = parseInt(url.split('-').pop() || '0', 10);
      const next1 = pageNum + 1;
      const next2 = pageNum + 2;

      return {
        url,
        status: 200,
        headers: { 'content-type': 'text/html' },
        html: `<html><head><title>Page ${pageNum}</title></head><body>
          <a href="https://example.com/page-${next1}">Next 1</a>
          <a href="https://example.com/page-${next2}">Next 2</a>
        </body></html>`,
      };
    });

    const storage = new JsonStorage({ outputPath: testOutputFile });

    const crawler = new WebCrawler(
      {
        seedUrls: ['https://example.com/page-0'],
        maxDepth: 10,
        maxPages: 3,
        concurrency: 1,
        requestDelay: 0,
      },
      { fetcher: mockFetcher, storage }
    );

    const results = await crawler.crawl();
    expect(results.length).toBe(3);
  });

  it('should restrict crawling to seed path prefix when scopedPathOnly is enabled', async () => {
    const pages: Record<string, string> = {
      'https://example.com/docs/js': `
        <html><body>
          <a href="/docs/js/array">Array Docs</a>
          <a href="/en-US/">Root Page</a>
        </body></html>
      `,
      'https://example.com/docs/js/array': `
        <html><body><a href="/docs/js/object">Object Docs</a></body></html>
      `,
      'https://example.com/en-US/': `
        <html><body><a href="/docs/css">CSS Docs</a></body></html>
      `,
    };

    vi.mocked(mockFetcher.fetch).mockImplementation(async (url: string) => {
      const html = pages[url] || null;
      return { url, status: html ? 200 : 404, headers: { 'content-type': 'text/html' }, html };
    });

    const crawler = new WebCrawler(
      {
        seedUrls: ['https://example.com/docs/js'],
        maxDepth: 3,
        maxPages: 10,
        scopedPathOnly: true,
        outputFile: testOutputFile,
      },
      { fetcher: mockFetcher, storage: new JsonStorage({ outputPath: testOutputFile }) }
    );

    const results = await crawler.crawl();
    const visitedUrls = results.map((p) => p.url);

    expect(visitedUrls).toContain('https://example.com/docs/js');
    expect(visitedUrls).toContain('https://example.com/docs/js/array');
    expect(visitedUrls).not.toContain('https://example.com/en-US/');
  });
});
