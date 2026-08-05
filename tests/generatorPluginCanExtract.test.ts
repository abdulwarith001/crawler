import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { GeneratorPlugin } from '../src/plugins/generatorPlugin.js';
import { CrawledPage } from '../src/types/index.js';

describe('GeneratorPlugin.canExtract() Multi-Heuristic Classification', () => {
  const plugin = new GeneratorPlugin();

  const createPage = (url: string, html: string): { page: CrawledPage; $: cheerio.CheerioAPI } => {
    const page: CrawledPage = {
      url,
      parent: null,
      depth: 1,
      status: 200,
      title: 'Test Page',
      html,
      links: [],
      crawledAt: new Date().toISOString(),
    };
    const $ = cheerio.load(html);
    return { page, $ };
  };

  it('should ACCEPT genuine generator product pages with strong DOM & URL signals', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/products/spg3000-24',
      `
      <html>
        <head><meta property="og:type" content="product" /></head>
        <body>
          <nav class="breadcrumb">Home > Products > SPG3000</nav>
          <h1 class="product-title">SPG3000 Generator</h1>
          <table class="product-specs">
            <tr><th>Power Output</th><td>2.8kW / 3.5KVA</td></tr>
            <tr><th>Fuel Type</th><td>Petrol</td></tr>
          </table>
        </body>
      </html>
      `
    );

    expect(plugin.canExtract(page, $)).toBe(true);
  });

  it('should REJECT the Homepage', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/',
      '<html><body><h1>Explore FIRMAN World</h1><a href="/products">Products</a></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT the Buying Guide page', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/buying-guide',
      '<html><body><h1>Buying Guide</h1><p>How to choose a generator...</p></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT the FAQ page', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/faqs',
      '<html><body><h1>Frequently Asked Questions</h1><p>Q: How to start?</p></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT the Manual & Downloads page', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/manual-downloads',
      '<html><body><h1>Manual Downloads</h1><a href="/doc.pdf">Download PDF</a></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT the Videos page', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/videos',
      '<html><body><h1>Videos & Media</h1><video src="demo.mp4"></video></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT News & Events pages', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/news-events',
      '<html><body><h1>News & Events</h1><p>Latest company news</p></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT Contact Us page', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/contact-us',
      '<html><body><h1>Contact Us</h1><form><input type="text"/></form></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT generic product listing page without product slug', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/products',
      '<html><body><h1>Our Products</h1><ul><li><a href="/products/spg3000">SPG3000</a></li></ul></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });

  it('should REJECT pages missing technical generator specs', () => {
    const { page, $ } = createPage(
      'https://www.sumecfirman.com/general-article',
      '<html><body><h1>General Blog Article</h1><p>Random text without power ratings or spec tables</p></body></html>'
    );
    expect(plugin.canExtract(page, $)).toBe(false);
  });
});
