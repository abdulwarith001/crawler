import { describe, it, expect } from 'vitest';
import { WikipediaRelevanceFilter } from '../../src/plugins/wikipedia/filters/wikipediaRelevanceFilter.js';
import { WikipediaCollector } from '../../src/plugins/wikipedia/wikipediaCollector.js';
import { WikiArticle } from '../../src/plugins/wikipedia/types/index.js';

describe('WikipediaRelevanceFilter Subsystem', () => {
  const filter = new WikipediaRelevanceFilter();

  describe('ACCEPT High-Confidence Technical Concepts, Protocols & History Exceptions', () => {
    const acceptedArticles = [
      'TCP',
      'DNS',
      'Git',
      'Linux',
      'Unix',
      'Docker',
      'Kubernetes',
      'RSA',
      'AES',
      'GraphQL',
      'Algorithm',
      'Data structure',
      'Operating system',
      'Compiler',
      'Machine learning',
      'Neural network',
      'Transformer (deep learning architecture)',
      'History of Unix',
      'History of programming languages',
      'History of operating systems',
      'History of computer science',
    ];

    for (const title of acceptedArticles) {
      it(`should ACCEPT "${title}" at depth 1 or 2`, () => {
        const result = filter.evaluate({
          candidateUrl: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`,
          depth: 2,
          seedTopic: 'Computer science',
        });
        expect(result.allowed).toBe(true);
        expect(result.score).toBeGreaterThanOrEqual(5.0);
        expect(result.signals).toBeDefined();
      });
    }
  });

  describe('REJECT Topic Drift (Biographies, Regional Histories, Awards, Off-topic)', () => {
    const rejectedArticles = [
      'History of computing in Poland',
      'History of computing in Romania',
      'History of computer hardware in Bulgaria',
      'History of computer hardware in Yugoslavia',
      'Thomas Harriot',
      'Charles Xavier Thomas',
      'List of pioneers in computer science',
      'Timeline of computing before 1950',
      'Computer science award',
      'University of Oxford',
      'Central Intelligence Agency',
    ];

    for (const title of rejectedArticles) {
      it(`should REJECT "${title}" at depth 2`, () => {
        const result = filter.evaluate({
          candidateUrl: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`,
          depth: 2,
          seedTopic: 'Computer science',
        });
        expect(result.allowed).toBe(false);
        expect(result.score).toBeLessThan(5.0);
        expect(result.signals).toBeDefined();
      });
    }
  });

  describe('Ambiguous Short Technical Aliases vs Weak Generic Penalties', () => {
    it('should override generic penalties for high-confidence technical acronyms (e.g. TCP, DNS, RSA)', () => {
      const tcpResult = filter.evaluate({
        candidateUrl: 'https://en.wikipedia.org/wiki/TCP',
        depth: 2,
        seedTopic: 'Computer science',
      });
      expect(tcpResult.allowed).toBe(true);
      expect(tcpResult.signals.technicalExactAlias).toBe(6.0);

      const rsaResult = filter.evaluate({
        candidateUrl: 'https://en.wikipedia.org/wiki/RSA_(cryptosystem)',
        depth: 2,
        seedTopic: 'Computer science',
      });
      expect(rsaResult.allowed).toBe(true);
    });
  });

  describe('Depth-Aware Threshold Behavior', () => {
    it('should ALWAYS accept seed topics at depth 0', () => {
      const result = filter.evaluate({
        candidateUrl: 'https://en.wikipedia.org/wiki/Computer_science',
        depth: 0,
        seedTopic: 'Computer science',
      });
      expect(result.allowed).toBe(true);
      expect(result.reason).toBe('seed_topic');
    });

    it('should enforce depth 1 (>= 2.0) and depth 2 (>= 5.0) thresholds', () => {
      const depth1Result = filter.evaluate({
        candidateUrl: 'https://en.wikipedia.org/wiki/Software_engineering',
        depth: 1,
        seedTopic: 'Computer science',
      });
      expect(depth1Result.allowed).toBe(true);

      const weakDepth2 = filter.evaluate({
        candidateUrl: 'https://en.wikipedia.org/wiki/Random_unrelated_concept_XYZ',
        depth: 2,
        seedTopic: 'Computer science',
      });
      expect(weakDepth2.allowed).toBe(false);
      expect(weakDepth2.reason).toBe('below_relevance_threshold');
    });
  });

  describe('Global URL Deduplication Across Seeds', () => {
    const mockFetcher = {
      fetchArticle: async (url: string, depth: number): Promise<WikiArticle | null> => {
        return {
          url,
          title: url.split('/wiki/')[1] || 'Article',
          depth,
          html: '<html><body>Content</body></html>',
          categories: [],
          references: [],
          links: ['https://en.wikipedia.org/wiki/Algorithm'],
          collectedAt: new Date().toISOString(),
        };
      },
    };

    it('should crawl the same URL discovered from multiple seeds only ONCE globally while preserving seed discovery metadata', async () => {
      const collector = new WikipediaCollector(mockFetcher);
      collector.resetGlobalVisited();

      const results = await collector.collect({
        seeds: ['Computer science', 'Data structure'],
        maxPages: 2,
        maxDepth: 1,
        outputDir: 'output/test_wiki_dedup',
        cacheDir: '.cache/test_wiki_dedup',
        fresh: true,
      });

      expect(results.length).toBe(2);

      const discoveringSeeds = collector.getSeedsForUrl('https://en.wikipedia.org/wiki/Algorithm');
      expect(discoveringSeeds.length).toBeGreaterThanOrEqual(1);
    });
  });
});
