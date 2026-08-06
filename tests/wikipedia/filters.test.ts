import { describe, it, expect } from 'vitest';
import { NamespaceFilter } from '../../src/plugins/wikipedia/filters/namespaceFilter.js';
import { WikiUrlNormalizer } from '../../src/plugins/wikipedia/filters/wikiUrlNormalizer.js';

describe('Wikipedia Filters Subsystem', () => {
  const filter = new NamespaceFilter();
  const normalizer = new WikiUrlNormalizer();

  describe('NamespaceFilter', () => {
    it('should allow valid main namespace Wikipedia article URLs', () => {
      expect(filter.isAllowed('https://en.wikipedia.org/wiki/Artificial_intelligence').allowed).toBe(true);
      expect(filter.isAllowed('https://en.wikipedia.org/wiki/Machine_learning').allowed).toBe(true);
      expect(filter.isAllowed('/wiki/Linux').allowed).toBe(true);
    });

    it('should reject non-article namespace pages', () => {
      expect(filter.isAllowed('/wiki/Talk:Artificial_intelligence').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/Category:Computer_science').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/Special:Random').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/Template:Infobox').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/File:Example.jpg').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/User:Jimmy_Wales').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/Portal:Technology').allowed).toBe(false);
      expect(filter.isAllowed('/wiki/Help:Contents').allowed).toBe(false);
    });

    it('should reject history and action query parameters', () => {
      expect(
        filter.isAllowed('https://en.wikipedia.org/w/index.php?title=AI&action=history').allowed
      ).toBe(false);
    });
  });

  describe('WikiUrlNormalizer', () => {
    it('should normalize topic strings into canonical Wikipedia URLs', () => {
      expect(normalizer.normalize('Artificial intelligence')).toBe(
        'https://en.wikipedia.org/wiki/Artificial_intelligence'
      );
      expect(normalizer.normalize('Transformer (deep learning)')).toBe(
        'https://en.wikipedia.org/wiki/Transformer_(deep_learning)'
      );
    });

    it('should resolve relative URLs and strip hash fragments', () => {
      expect(normalizer.normalize('/wiki/Machine_learning#References')).toBe(
        'https://en.wikipedia.org/wiki/Machine_learning'
      );
    });

    it('should extract title from canonical Wikipedia URL', () => {
      expect(normalizer.extractTitle('https://en.wikipedia.org/wiki/Artificial_intelligence')).toBe(
        'Artificial intelligence'
      );
      expect(normalizer.extractTitle('https://en.wikipedia.org/wiki/Machine_learning')).toBe(
        'Machine learning'
      );
    });
  });
});
