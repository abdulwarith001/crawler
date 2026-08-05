import { describe, it, expect } from 'vitest';
import { FuelNormalizer } from '../src/transformers/fuelNormalizer.js';
import { ModelCleaner } from '../src/transformers/modelCleaner.js';
import { PowerCategoryTransformer } from '../src/transformers/powerCategoryTransformer.js';
import { AvailabilityTransformer } from '../src/transformers/availabilityTransformer.js';
import { UpcSanitizer } from '../src/transformers/upcSanitizer.js';
import { ReadingTimeTransformer } from '../src/transformers/readingTimeTransformer.js';
import { WordCountTransformer } from '../src/transformers/wordCountTransformer.js';
import { TagNormalizer } from '../src/transformers/tagNormalizer.js';
import { AuthorNormalizer } from '../src/transformers/authorNormalizer.js';
import { SummaryExcerptTransformer } from '../src/transformers/summaryExcerptTransformer.js';
import { DomainExtractor } from '../src/transformers/domainExtractor.js';
import { TimestampEnricher } from '../src/transformers/timestampEnricher.js';

describe('New Domain Transformers', () => {
  it('FuelNormalizer should normalize fuel strings to canonical values', () => {
    const t = new FuelNormalizer();
    expect(t.transform({ fuel: 'gasoline' }).fuel).toBe('Petrol');
    expect(t.transform({ fuel: 'DIESEL' }).fuel).toBe('Diesel');
  });

  it('ModelCleaner should strip trailing factory SKU IDs', () => {
    const t = new ModelCleaner();
    expect(t.transform({ model: 'SPG3000-24' }).model).toBe('SPG3000');
  });

  it('PowerCategoryTransformer should classify power tiers', () => {
    const t = new PowerCategoryTransformer();
    expect(t.transform({ power_kw: 1.5 }).power_category).toBe('Portable');
    expect(t.transform({ power_kw: 6.0 }).power_category).toBe('Home Backup');
    expect(t.transform({ power_kw: 12.0 }).power_category).toBe('Commercial / Heavy Duty');
  });

  it('AvailabilityTransformer should parse stock status and quantity', () => {
    const t = new AvailabilityTransformer();
    const res = t.transform({ availability: 'In stock (22 available)' });
    expect(res.in_stock).toBe(true);
    expect(res.stock_quantity).toBe(22);
  });

  it('UpcSanitizer should clean UPC barcodes', () => {
    const t = new UpcSanitizer();
    expect(t.transform({ upc: ' #a897fe ' }).upc).toBe('a897fe');
  });

  it('ReadingTimeTransformer should calculate reading minutes', () => {
    const t = new ReadingTimeTransformer();
    const content = 'word '.repeat(400);
    expect(t.transform({ content }).reading_time_minutes).toBe(2);
  });

  it('WordCountTransformer should count words and characters', () => {
    const t = new WordCountTransformer();
    const res = t.transform({ content: 'Building a crawler in TypeScript' });
    expect(res.word_count).toBe(5);
    expect(res.character_count).toBe(32);
  });

  it('TagNormalizer should clean, lowercase, and deduplicate tags', () => {
    const t = new TagNormalizer();
    const res = t.transform({ tags: ['#React ', 'REACT', 'javascript'] });
    expect(res.tags).toEqual(['react', 'javascript']);
  });

  it('AuthorNormalizer should strip By prefixes', () => {
    const t = new AuthorNormalizer();
    expect(t.transform({ author: 'By Alex Mercer' }).author).toBe('Alex Mercer');
  });

  it('SummaryExcerptTransformer should generate truncated preview snippet', () => {
    const t = new SummaryExcerptTransformer();
    const longText = 'A '.repeat(200);
    const res = t.transform({ content: longText });
    expect(res.excerpt.endsWith('...')).toBe(true);
    expect(res.excerpt.length).toBeLessThanOrEqual(150);
  });

  it('DomainExtractor should extract domain hostname from URL', () => {
    const t = new DomainExtractor();
    expect(t.transform({ url: 'https://react.dev/reference/react' }).domain).toBe('react.dev');
  });

  it('TimestampEnricher should attach processedAt timestamp', () => {
    const t = new TimestampEnricher();
    expect(t.transform({}).processedAt).toBeDefined();
  });
});
