import { describe, it, expect } from 'vitest';
import { WikitextCleaner } from '../../../src/plugins/wikipedia_dump/cleaner/wikitextCleaner.js';

describe('WikitextCleaner', () => {
  const cleaner = new WikitextCleaner();

  it('should extract categories from wikitext', () => {
    const wikitext = `
      Some article text.
      [[Category:Computer science]]
      [[Category:Algorithms|*]]
    `;
    const categories = cleaner.extractCategories(wikitext);
    expect(categories).toContain('Computer science');
    expect(categories).toContain('Algorithms');
  });

  it('should detect disambiguation and list pages', () => {
    expect(cleaner.isDisambiguationOrList('List of algorithms', '')).toBe(true);
    expect(cleaner.isDisambiguationOrList('Python (disambiguation)', '')).toBe(true);
    expect(cleaner.isDisambiguationOrList('Algorithm', '{{disambiguation}}')).toBe(true);
    expect(cleaner.isDisambiguationOrList('Algorithm', 'An algorithm is a procedure.')).toBe(false);
  });

  it('should clean wikitext formatting and inject Line 1 header', () => {
    const rawWikitext = `
      {{Infobox algorithm
      | name = QuickSort
      }}
      '''Quicksort''' is an efficient [[sorting algorithm]]<ref>Hoare, 1961</ref>.

      == Overview ==
      Quicksort is a [[divide-and-conquer algorithm|divide and conquer]] method.

      == References ==
      {{reflist}}
    `;

    const cleaned = cleaner.cleanWikitext('Quicksort', rawWikitext);

    expect(cleaned.startsWith('// wikipedia/Quicksort.md')).toBe(true);
    expect(cleaned).toContain('# Quicksort');
    expect(cleaned).toContain('**Quicksort** is an efficient sorting algorithm');
    expect(cleaned).toContain('## Overview');
    expect(cleaned).toContain('divide and conquer method');
    expect(cleaned).not.toContain('{{Infobox');
    expect(cleaned).not.toContain('<ref>');
    expect(cleaned).not.toContain('== References ==');
  });
});
