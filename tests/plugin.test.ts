import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { Plugin } from '../src/plugins/plugin.js';
import { CrawledPage } from '../src/types/index.js';

interface DummyProduct {
  name: string;
  price: number;
}

class TestProductPlugin implements Plugin<DummyProduct> {
  readonly name = 'TestProductPlugin';

  canExtract(page: CrawledPage): boolean {
    return page.url.includes('/products/');
  }

  extract(page: CrawledPage, $: cheerio.CheerioAPI): DummyProduct | null {
    const name = $('.product-name').text().trim();
    const priceText = $('.product-price').text().trim().replace(/[^0-9.]/g, '');

    if (!name || !priceText) return null;

    return {
      name,
      price: parseFloat(priceText),
    };
  }
}

describe('Plugin Abstraction', () => {
  const plugin = new TestProductPlugin();

  const productPage: CrawledPage = {
    url: 'https://example.com/products/item-1',
    parent: null,
    depth: 1,
    status: 200,
    title: 'Item 1',
    html: '<html><body><h1 class="product-name">Super Generator</h1><span class="product-price">$499.99</span></body></html>',
    links: [],
    crawledAt: new Date().toISOString(),
  };

  const aboutPage: CrawledPage = {
    url: 'https://example.com/about',
    parent: null,
    depth: 1,
    status: 200,
    title: 'About',
    html: '<html><body><h1>About Us</h1></body></html>',
    links: [],
    crawledAt: new Date().toISOString(),
  };

  it('should correctly evaluate canExtract route matching', () => {
    expect(plugin.canExtract(productPage)).toBe(true);
    expect(plugin.canExtract(aboutPage)).toBe(false);
  });

  it('should extract structured data using provided Cheerio instance', () => {
    const $ = cheerio.load(productPage.html!);
    const data = plugin.extract(productPage, $);

    expect(data).toEqual({
      name: 'Super Generator',
      price: 499.99,
    });
  });

  it('should return null if target DOM elements are missing', () => {
    const $ = cheerio.load('<html><body><div class="empty"></div></body></html>');
    const data = plugin.extract(productPage, $);

    expect(data).toBeNull();
  });
});
