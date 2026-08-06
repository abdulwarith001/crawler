import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { LinkExtractor } from '../../../src/extractors/documentation/html/linkExtractor.js';

describe('LinkExtractor Subsystem', () => {
  const extractor = new LinkExtractor();

  it('should extract anchor links and determine internal vs external status correctly', () => {
    const html = `
      <nav>
        <a href="/docs/installation">Installation</a>
        <a href="#api">API Reference</a>
        <a href="https://github.com/facebook/react">GitHub Repo</a>
      </nav>
    `;

    const $ = cheerio.load(html);
    const links = extractor.extractLinks($, 'https://react.dev/docs');

    expect(links).toHaveLength(3);

    expect(links[0].text).toBe('Installation');
    expect(links[0].href).toBe('/docs/installation');
    expect(links[0].isInternal).toBe(true);

    expect(links[1].text).toBe('API Reference');
    expect(links[1].href).toBe('#api');
    expect(links[1].isInternal).toBe(true);

    expect(links[2].text).toBe('GitHub Repo');
    expect(links[2].href).toBe('https://github.com/facebook/react');
    expect(links[2].isInternal).toBe(false);
  });
});
