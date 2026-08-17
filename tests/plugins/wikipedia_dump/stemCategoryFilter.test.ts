import { describe, it, expect } from 'vitest';
import { StemCategoryFilter } from '../../../src/plugins/wikipedia_dump/cleaner/stemCategoryFilter.js';

describe('StemCategoryFilter', () => {
  const filter = new StemCategoryFilter();

  it('should identify technical & STEM articles', () => {
    expect(filter.isStemArticle('Binary search algorithm', ['Computer science', 'Search algorithms'], '')).toBe(true);
    expect(filter.isStemArticle('Quantum mechanics', ['Physics'], 'Theory of quantum states')).toBe(true);
    expect(filter.isStemArticle('Operating system', [], 'An operating system manages hardware')).toBe(true);
  });

  it('should reject non-technical articles', () => {
    expect(filter.isStemArticle('Taylor Swift discography', ['Pop music', 'American singers'], 'Pop album sales')).toBe(false);
    expect(filter.isStemArticle('1994 FIFA World Cup', ['Football tournaments'], 'Soccer final match')).toBe(false);
  });
});
