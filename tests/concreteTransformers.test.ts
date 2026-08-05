import { describe, it, expect } from 'vitest';
import { BrandTransformer } from '../src/transformers/brandTransformer.js';
import { PowerTransformer } from '../src/transformers/powerTransformer.js';
import { PriceTransformer } from '../src/transformers/priceTransformer.js';
import { RatingTransformer } from '../src/transformers/ratingTransformer.js';
import { DateTransformer } from '../src/transformers/dateTransformer.js';
import { SlugTransformer } from '../src/transformers/slugTransformer.js';

describe('Concrete Transformers', () => {
  it('BrandTransformer should standardize brand casing', () => {
    const transformer = new BrandTransformer();
    const result = transformer.transform({ brand: 'FIRMAN' });
    expect(result.brand).toBe('Firman');
  });

  it('PowerTransformer should parse power strings into watts and kw', () => {
    const transformer = new PowerTransformer();
    const result1 = transformer.transform({ power: '6000W' });
    expect(result1.power_watts).toBe(6000);
    expect(result1.power_kw).toBe(6);

    const result2 = transformer.transform({ power: '3.5KW' });
    expect(result2.power_watts).toBe(3500);
    expect(result2.power_kw).toBe(3.5);
  });

  it('PriceTransformer should parse currency strings into numbers and ISO currency codes', () => {
    const transformer = new PriceTransformer();
    const result = transformer.transform({ price: '£51.77' });
    expect(result.price).toBe(51.77);
    expect(result.currency).toBe('GBP');
  });

  it('RatingTransformer should convert textual ratings to 1-5 integers', () => {
    const transformer = new RatingTransformer();
    const result = transformer.transform({ rating: 'Three' });
    expect(result.rating_num).toBe(3);
  });

  it('DateTransformer should normalize date strings to ISO YYYY-MM-DD', () => {
    const transformer = new DateTransformer();
    const result = transformer.transform({ publishedAt: 'August 4, 2026' });
    expect(result.publishedAt).toBe('2026-08-04');
  });

  it('SlugTransformer should generate URL-friendly slug handles', () => {
    const transformer = new SlugTransformer();
    const result = transformer.transform({ title: 'Building a Web Crawler in TypeScript!' });
    expect(result.slug).toBe('building-a-web-crawler-in-typescript');
  });
});
