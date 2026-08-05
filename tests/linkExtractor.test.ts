import { describe, it, expect } from 'vitest';
import { LinkExtractor } from '../src/parser/linkExtractor.js';

describe('LinkExtractor', () => {
  const baseUrl = 'https://example.com/blog/';

  it('should extract title and normalized absolute links', () => {
    const html = `
      <!DOCTYPE html>
      <html>
        <head><title>   Blog Homepage  </title></head>
        <body>
          <a href="/about">About Us</a>
          <a href="https://example.com/contact">Contact</a>
          <a href="post-1">Post 1</a>
        </body>
      </html>
    `;

    const result = LinkExtractor.extract(html, baseUrl);

    expect(result.title).toBe('Blog Homepage');
    expect(result.links).toEqual([
      'https://example.com/about',
      'https://example.com/contact',
      'https://example.com/blog/post-1',
    ]);
  });

  it('should filter out invalid and non-web protocols', () => {
    const html = `
      <html>
        <body>
          <a href="mailto:support@example.com">Email Us</a>
          <a href="tel:+123456789">Call Us</a>
          <a href="javascript:void(0)">Do Nothing</a>
          <a href="#section">Jump Section</a>
          <a href="">Empty Link</a>
          <a href="/valid-page">Valid Page</a>
        </body>
      </html>
    `;

    const result = LinkExtractor.extract(html, baseUrl);

    expect(result.links).toEqual(['https://example.com/valid-page']);
  });

  it('should deduplicate identical target links on the same page', () => {
    const html = `
      <html>
        <body>
          <a href="/about">About</a>
          <a href="/about/">About Slash</a>
          <a href="https://example.com/about#team">About Hash</a>
        </body>
      </html>
    `;

    const result = LinkExtractor.extract(html, baseUrl);

    // All 3 variations normalize to 'https://example.com/about'
    expect(result.links).toEqual(['https://example.com/about']);
  });

  it('should return null for title if <title> tag is missing or empty', () => {
    const html1 = '<html><body><a href="/test">Test</a></body></html>';
    const html2 = '<html><head><title>   </title></head><body></body></html>';

    expect(LinkExtractor.extract(html1, baseUrl).title).toBeNull();
    expect(LinkExtractor.extract(html2, baseUrl).title).toBeNull();
  });

  it('should handle empty or invalid HTML strings gracefully', () => {
    expect(LinkExtractor.extract('', baseUrl)).toEqual({ title: null, links: [] });
    // @ts-expect-error testing runtime robustness
    expect(LinkExtractor.extract(null, baseUrl)).toEqual({ title: null, links: [] });
  });
});
