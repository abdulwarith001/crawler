import { describe, it, expect } from 'vitest';
import { ArticleAdapter } from '../src/adapters/articleAdapter.js';
import { BookAdapter } from '../src/adapters/bookAdapter.js';
import { GeneratorAdapter } from '../src/adapters/generatorAdapter.js';

describe('Document Adapters', () => {
  describe('ArticleAdapter', () => {
    it('should convert article record into normalized Document object', () => {
      const adapter = new ArticleAdapter();
      const record = {
        title: 'Building a Web Crawler in TypeScript',
        content: 'In this article we design a 3-stage crawling engine.',
        author: 'Alex Mercer',
        publishedAt: '2026-08-04',
        tags: ['typescript', 'web-scraping'],
        slug: 'building-a-web-crawler-in-typescript',
        url: 'https://dev.to/alex/crawler-101',
      };

      const doc = adapter.toDocument(record);

      expect(doc.id).toBe('building-a-web-crawler-in-typescript');
      expect(doc.text).toBe('Building a Web Crawler in TypeScript\n\nIn this article we design a 3-stage crawling engine.');
      expect(doc.metadata.author).toBe('Alex Mercer');
      expect(doc.metadata.tags).toEqual(['typescript', 'web-scraping']);
    });
  });

  describe('BookAdapter', () => {
    it('should convert book record into normalized Document object', () => {
      const adapter = new BookAdapter();
      const record = {
        title: 'A Light in the Attic',
        price: 51.77,
        price_formatted: '£51.77',
        rating: 'Three',
        availability: 'In stock (22 available)',
        upc: 'a897fe315d',
        url: 'https://books.toscrape.com/a-light-in-the-attic_1000/index.html',
      };

      const doc = adapter.toDocument(record);

      expect(doc.id).toBe('a897fe315d');
      expect(doc.text).toContain('Title: A Light in the Attic');
      expect(doc.text).toContain('Price: £51.77');
      expect(doc.metadata.price).toBe(51.77);
    });
  });

  describe('GeneratorAdapter', () => {
    it('should convert generator record into normalized Document object', () => {
      const adapter = new GeneratorAdapter();
      const record = {
        brand: 'Firman',
        model: 'SPG3000',
        fuel: 'Petrol',
        power_kw: 3.0,
        type: 'Portable',
        url: 'https://www.sumecfirman.com/spg3000',
      };

      const doc = adapter.toDocument(record);

      expect(doc.id).toBe('SPG3000');
      expect(doc.text).toContain('Generator: Firman SPG3000');
      expect(doc.text).toContain('Power Output: 3kW');
      expect(doc.metadata.brand).toBe('Firman');
    });
  });
});
