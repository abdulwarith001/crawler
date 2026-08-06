import { describe, it, expect } from 'vitest';
import { WikiFilter } from '../../../src/transformers/wikipedia/filter/wikiFilter.js';

describe('WikiFilter Subsystem', () => {
  const filter = new WikiFilter();

  it('should sanitize raw text by stripping citation brackets and edit links', () => {
    const raw = 'An operating system manages hardware [1][citation needed] and resources [edit].';
    const cleaned = filter.sanitizeText(raw);
    expect(cleaned).toBe('An operating system manages hardware and resources.');
  });

  it('should reject reference, see also, and external link sections', () => {
    expect(filter.shouldIncludeSection('History')).toBe(true);
    expect(filter.shouldIncludeSection('Architecture')).toBe(true);
    expect(filter.shouldIncludeSection('References')).toBe(false);
    expect(filter.shouldIncludeSection('See also')).toBe(false);
    expect(filter.shouldIncludeSection('External links')).toBe(false);
  });
});
